import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm


WINDOW_SIZE = 30
STEP_SIZE = 1
PRED_HORIZON = 1
TARGET_COL = 8
BATCH_SIZE = 256
LEARNING_RATE = 0.001
N_REGIMES = 3
TRAINING_EPOCHS = 100
LSTM_HIDDEN_DIM = 256
LSTM_NUM_LAYERS = 2
MASKING_RATIO = 0.10
NOISE_STD = 0.05


class FlowBasinDataset(Dataset):
    def __init__(
        self,
        flow_data,
        window_size=WINDOW_SIZE,
        step=STEP_SIZE,
        pred_horizon=PRED_HORIZON,
        target_col=TARGET_COL,
        mode="contrastive",
        standardize=True,
        mean_std=None,
    ):
        self.flow_data = flow_data
        self.window_size = window_size
        self.step = step
        self.pred_horizon = pred_horizon
        self.target_col = target_col
        self.mode = mode
        self.standardize = standardize
        self.index_map = []

        for basin_id, seq in flow_data.items():
            n_windows = max(len(seq) - window_size - pred_horizon, 0) // step + 1
            for i in range(n_windows):
                self.index_map.append((basin_id, i * step))

        self.other_cols = None
        for _, seq in flow_data.items():
            self.other_cols = [i for i in range(seq.shape[1]) if i != target_col]
            break

        if standardize:
            if mean_std is None:
                all_data = np.concatenate([seq[:, self.other_cols] for seq in flow_data.values()], axis=0)
                self.mean = all_data.mean(axis=0)
                self.std = all_data.std(axis=0) + 1e-8
            else:
                self.mean = mean_std["mean"]
                self.std = mean_std["std"]

    def __len__(self):
        return len(self.index_map)

    def time_augment(self, x):
        x = x.clone()
        n_mask = max(1, int(round(x.size(0) * MASKING_RATIO)))
        mask_idx = torch.randperm(x.size(0))[:n_mask]
        x[mask_idx] = 0
        x = x + NOISE_STD * torch.randn_like(x)
        return x

    def __getitem__(self, idx):
        basin_id, start_idx = self.index_map[idx]
        seq = self.flow_data[basin_id]
        x = seq[start_idx : start_idx + self.window_size]
        x = x[:, self.other_cols]
        x = torch.tensor(x, dtype=torch.float32)

        if self.standardize:
            mean = torch.tensor(self.mean, dtype=torch.float32)
            std = torch.tensor(self.std, dtype=torch.float32)
            x = (x - mean) / std

        if self.mode == "contrastive":
            return self.time_augment(x), self.time_augment(x)

        y = seq[
            start_idx + self.window_size : start_idx + self.window_size + self.pred_horizon,
            self.target_col,
        ]
        y = torch.tensor(y, dtype=torch.float32)
        return x, y, basin_id


class LSTMEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dim=LSTM_HIDDEN_DIM, num_layers=LSTM_NUM_LAYERS):
        super().__init__()
        self.lstm = nn.LSTM(
            input_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
        )

    def forward(self, x):
        _, (h, _) = self.lstm(x)
        return F.normalize(h[-1], dim=1)


def contrastive_loss_level1(emb, tau=0.1):
    emb = F.normalize(emb, dim=1)
    sim = emb @ emb.T / tau
    sim = sim - sim.max(dim=1, keepdim=True)[0]

    n = emb.size(0)
    batch = n // 2
    pos_mask = torch.zeros(n, n, device=emb.device)
    for i in range(batch):
        pos_mask[i, i + batch] = 1
        pos_mask[i + batch, i] = 1

    exp_sim = torch.exp(sim)
    denom = exp_sim.sum(dim=1) - torch.exp(torch.diag(sim))
    pos = (exp_sim * pos_mask).sum(dim=1)
    loss = -torch.log((pos + 1e-8) / (denom + 1e-8))
    return loss.mean()


def train_encoder(
    dataset,
    flow_data,
    hidden_dim=LSTM_HIDDEN_DIM,
    num_layers=LSTM_NUM_LAYERS,
    batch_size=BATCH_SIZE,
    epochs=TRAINING_EPOCHS,
    lr=LEARNING_RATE,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    any_basin = next(iter(flow_data.values()))
    input_dim = any_basin.shape[1] - 1
    encoder = LSTMEncoder(input_dim, hidden_dim, num_layers=num_layers).to(device)
    optimizer = torch.optim.Adam(encoder.parameters(), lr=lr)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0)

    for epoch in range(epochs):
        total = 0
        for x1, x2 in tqdm(loader, desc=f"Encoder epoch {epoch + 1}/{epochs}"):
            x1 = x1.to(device)
            x2 = x2.to(device)
            optimizer.zero_grad()
            z1 = encoder(x1)
            z2 = encoder(x2)
            emb = torch.cat([z1, z2], dim=0)
            loss = contrastive_loss_level1(emb)
            loss.backward()
            optimizer.step()
            total += loss.item() * x1.size(0)
        print(f"Encoder epoch {epoch + 1}/{epochs}, loss={total / len(dataset):.6f}")

    return encoder


def get_sample_embeddings(encoder, dataset, batch_size=BATCH_SIZE):
    device = next(encoder.parameters()).device
    encoder.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    all_embs = []

    with torch.no_grad():
        for batch in tqdm(loader, desc="Embedding samples"):
            batch_x = batch[0].to(device)
            emb = encoder(batch_x)
            all_embs.append(emb.cpu())

    return torch.cat(all_embs, dim=0).numpy()


def fit_sample_clustering(X_emb, n_clusters=N_REGIMES):
    kmeans = KMeans(n_clusters=n_clusters, random_state=0, n_init=10)
    labels = kmeans.fit_predict(X_emb)
    centers = kmeans.cluster_centers_
    print("Cluster distribution:", np.bincount(labels))
    return labels, centers


def compute_soft_weights(X_emb, centers, temperature=1.0):
    dists = np.linalg.norm(X_emb[:, None, :] - centers[None, :, :], axis=-1)
    weights = np.exp(-dists / temperature)
    weights = weights / np.sum(weights, axis=1, keepdims=True)
    return weights


class LSTMPredictor(nn.Module):
    def __init__(
        self,
        input_dim,
        hidden_dim=LSTM_HIDDEN_DIM,
        pred_horizon=PRED_HORIZON,
        num_layers=LSTM_NUM_LAYERS,
    ):
        super().__init__()
        self.lstm = nn.LSTM(
            input_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
        )
        self.fc = nn.Linear(hidden_dim, pred_horizon)

    def forward(self, x):
        _, (h, _) = self.lstm(x)
        return self.fc(h[-1])


def train_predictor(
    model,
    dataset,
    batch_size=BATCH_SIZE,
    epochs=TRAINING_EPOCHS,
    lr=LEARNING_RATE,
    device=None,
):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for batch in loader:
            x = batch[0].to(device)
            y = batch[1].to(device)
            optimizer.zero_grad()
            pred = model(x)
            loss = criterion(pred, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * x.size(0)
        print(f"Predictor epoch {epoch + 1}/{epochs}, loss={total_loss / len(dataset):.6f}")

    return model


def predict_new_basin(
    new_flow,
    encoder,
    models,
    cluster_centers,
    mean_std,
    window_size=WINDOW_SIZE,
    step=STEP_SIZE,
    pred_horizon=PRED_HORIZON,
    device=None,
):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    new_dataset = FlowBasinDataset(
        new_flow,
        window_size=window_size,
        step=step,
        pred_horizon=pred_horizon,
        target_col=TARGET_COL,
        mode="supervised",
        standardize=True,
        mean_std=mean_std,
    )

    encoder.to(device).eval()
    new_embs = []
    y_true_list = []

    for i in range(len(new_dataset)):
        x, y, _ = new_dataset[i]
        y_true_list.append(y.numpy())
        x = x.unsqueeze(0).to(device)
        with torch.no_grad():
            emb = encoder(x).cpu().squeeze(0)
        new_embs.append(emb.numpy())

    new_embs = np.stack(new_embs)
    weights = compute_soft_weights(new_embs, cluster_centers, temperature=1.0)
    y_true = np.stack(y_true_list)
    preds = []

    for i, (x, _, _) in enumerate(new_dataset):
        x = x.unsqueeze(0).to(device)
        current_weights = weights[i]
        selected_indices = np.argsort(current_weights)[-len(models) :][::-1]
        sample_preds = []
        selected_weights = []

        for k in selected_indices:
            model = models[int(k)].to(device)
            model.eval()
            with torch.no_grad():
                y_pred = model(x)
                sample_preds.append(y_pred.cpu().numpy().squeeze(0))
                selected_weights.append(current_weights[k])

        sample_preds = np.stack(sample_preds)
        selected_weights = np.array(selected_weights)
        selected_weights = selected_weights / np.sum(selected_weights)
        final_pred = np.sum(selected_weights[:, None] * sample_preds, axis=0)
        preds.append(final_pred)

    preds = np.stack(preds)
    basin_id = list(new_flow.keys())[0]
    series_len = len(new_flow[basin_id])
    pred_series = np.zeros(series_len)
    y_series = np.zeros(series_len)
    counts = np.zeros(series_len)

    for i, start in enumerate(range(0, series_len - window_size, step)):
        end = start + pred_horizon
        end = min(end, series_len)
        pred_series[start:end] += preds[i][: end - start]
        y_series[start:end] += y_true[i][: end - start]
        counts[start:end] += 1

    counts[counts == 0] = 1
    pred_series = pred_series / counts
    y_series = y_series / counts

    return pred_series, y_series


def compute_metrics(y_true, y_pred):
    y_true = np.array(y_true).flatten()
    y_pred = np.array(y_pred).flatten()
    mse = np.mean((y_true - y_pred) ** 2)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(y_true - y_pred))
    denom = np.sum((y_true - np.mean(y_true)) ** 2)
    nse = 1 - np.sum((y_true - y_pred) ** 2) / denom
    r2 = nse
    return {"MSE": mse, "RMSE": rmse, "MAE": mae, "NSE": nse, "R2": r2}


def save_pickle(obj, filepath):
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    with filepath.open("wb") as f:
        pickle.dump(obj, f)


def load_pickle(filepath):
    with Path(filepath).open("rb") as f:
        return pickle.load(f)


def save_encoder(encoder, filepath):
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    torch.save(encoder.state_dict(), filepath)


def load_encoder(encoder_class, filepath, input_dim, hidden_dim=LSTM_HIDDEN_DIM, num_layers=LSTM_NUM_LAYERS, device=None):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder = encoder_class(input_dim, hidden_dim, num_layers=num_layers)
    encoder.load_state_dict(torch.load(filepath, map_location="cpu"))
    encoder.eval()
    return encoder.to(device)


def save_cluster_models(models, model_dir):
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    for cluster_id, model in models.items():
        torch.save(model.state_dict(), model_dir / f"cluster_{cluster_id}_model.pth")


def load_cluster_model(model_class, filepath, input_dim, hidden_dim=LSTM_HIDDEN_DIM, pred_horizon=PRED_HORIZON, device=None):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model_class(input_dim=input_dim, hidden_dim=hidden_dim, pred_horizon=pred_horizon)
    model.load_state_dict(torch.load(filepath, map_location=device))
    model.to(device)
    model.eval()
    return model


def load_all_cluster_models(
    n_clusters,
    input_dim,
    model_dir,
    hidden_dim=LSTM_HIDDEN_DIM,
    pred_horizon=PRED_HORIZON,
    device=None,
):
    models = {}
    model_dir = Path(model_dir)
    for c in range(n_clusters):
        model_path = model_dir / f"cluster_{c}_model.pth"
        models[c] = load_cluster_model(
            LSTMPredictor,
            model_path,
            input_dim,
            hidden_dim,
            pred_horizon,
            device=device,
        )
    return models


def visualize_clusters_pca(X_emb, labels, title="PCA Visualization of Clusters", save_path=None, n_components=3, sample_size=2000000):
    import matplotlib.pyplot as plt

    if len(X_emb) > sample_size:
        indices = np.random.choice(len(X_emb), size=sample_size, replace=False)
        X_emb_sampled = X_emb[indices]
        labels_sampled = labels[indices]
    else:
        X_emb_sampled = X_emb
        labels_sampled = labels

    pca = PCA(n_components=n_components, random_state=42)
    X_pca = pca.fit_transform(X_emb_sampled)
    unique_labels = np.unique(labels_sampled)
    colors = plt.cm.viridis(np.linspace(0, 1, len(unique_labels)))

    if n_components == 2:
        plt.figure(figsize=(11, 8))
        for i, label in enumerate(unique_labels):
            mask = labels_sampled == label
            plt.scatter(X_pca[mask, 0], X_pca[mask, 1], c=[colors[i]], label=f"Cluster {label}", alpha=0.7)
        plt.legend()
        plt.xlabel("PCA Component 1")
        plt.ylabel("PCA Component 2")
        plt.title(title)
        plt.grid(True, alpha=0.3)
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.show()
    elif n_components == 3:
        fig = plt.figure(figsize=(11, 8))
        ax = fig.add_subplot(111, projection="3d")
        for i, label in enumerate(unique_labels):
            mask = labels_sampled == label
            ax.scatter(X_pca[mask, 0], X_pca[mask, 1], X_pca[mask, 2], c=[colors[i]], label=f"Cluster {label}", alpha=0.7)
        ax.legend()
        ax.set_xlabel("PCA Component 1")
        ax.set_ylabel("PCA Component 2")
        ax.set_zlabel("PCA Component 3")
        ax.set_title(title)
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.show()
    else:
        raise ValueError("n_components must be 2 or 3 for visualization")

    return X_pca


def visualize_clusters_pca_then_tsne(X_emb, labels, title="PCA-t-SNE Visualization", pca_components=50, sample_size=2000, save_path=None):
    import matplotlib.pyplot as plt

    if len(X_emb) > sample_size:
        indices = np.random.choice(len(X_emb), size=sample_size, replace=False)
        X_sampled = X_emb[indices]
        labels_sampled = labels[indices]
    else:
        X_sampled = X_emb
        labels_sampled = labels

    pca = PCA(n_components=min(pca_components, X_sampled.shape[1]), random_state=42)
    X_pca = pca.fit_transform(X_sampled)
    tsne = TSNE(n_components=2, random_state=42, perplexity=30, max_iter=300)
    X_tsne = tsne.fit_transform(X_pca)
    plt.figure(figsize=(10, 8))
    scatter = plt.scatter(X_tsne[:, 0], X_tsne[:, 1], c=labels_sampled, cmap="viridis", alpha=0.7)
    plt.colorbar(scatter)
    plt.title(title)
    plt.xlabel("t-SNE Component 1")
    plt.ylabel("t-SNE Component 2")
    plt.grid(True, alpha=0.3)
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()
    return X_tsne


def save_predictions_to_csv(pred_series_dict, y_series_dict, save_dir):
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    for basin_name in pred_series_dict.keys():
        df = pd.DataFrame(
            {
                "Time": range(len(pred_series_dict[basin_name])),
                "True_Value": y_series_dict[basin_name],
                "Predicted_Value": pred_series_dict[basin_name],
            }
        )
        df.to_csv(save_dir / f"{basin_name}_predictions.csv", index=False)


def save_metrics_to_csv(metrics_dict, save_dir):
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    basin_names = list(metrics_dict.keys())
    df = pd.DataFrame(
        {
            "Basin": basin_names,
            "NSE": [metrics_dict[basin]["NSE"] for basin in basin_names],
            "RMSE": [metrics_dict[basin]["RMSE"] for basin in basin_names],
            "MAE": [metrics_dict[basin]["MAE"] for basin in basin_names],
        }
    )
    df.to_csv(save_dir / "basin_metrics.csv", index=False)
    return df


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-data", default="data/flow_data.pkl")
    parser.add_argument("--test-data", default="data/flow_data_test.pkl")
    parser.add_argument("--embedding-path", default="artifacts/embeddings.pkl")
    parser.add_argument("--encoder-path", default="artifacts/encoder.pth")
    parser.add_argument("--cluster-center-path", default="artifacts/cluster_centers.pkl")
    parser.add_argument("--model-dir", default="artifacts/regime_models")
    parser.add_argument("--output-dir", default="results/rart")
    parser.add_argument("--train-encoder", action="store_true")
    parser.add_argument("--compute-embeddings", action="store_true")
    parser.add_argument("--train-regime-models", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    flow_data = load_pickle(args.train_data)
    train_dataset = FlowBasinDataset(
        flow_data,
        window_size=WINDOW_SIZE,
        step=STEP_SIZE,
        pred_horizon=PRED_HORIZON,
        mode="contrastive",
        standardize=True,
    )
    mean_std = {"mean": train_dataset.mean, "std": train_dataset.std}
    supervised_dataset = FlowBasinDataset(
        flow_data,
        window_size=WINDOW_SIZE,
        step=STEP_SIZE,
        pred_horizon=PRED_HORIZON,
        mode="supervised",
        standardize=True,
        mean_std=mean_std,
    )
    input_dim = next(iter(flow_data.values())).shape[1] - 1
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.train_encoder:
        encoder = train_encoder(train_dataset, flow_data)
        save_encoder(encoder, args.encoder_path)
    else:
        encoder = load_encoder(LSTMEncoder, args.encoder_path, input_dim, LSTM_HIDDEN_DIM, LSTM_NUM_LAYERS, device)

    if args.compute_embeddings:
        X_emb = get_sample_embeddings(encoder, supervised_dataset, batch_size=BATCH_SIZE)
        save_pickle(X_emb, args.embedding_path)
    else:
        X_emb = load_pickle(args.embedding_path)

    labels, cluster_centers = fit_sample_clustering(X_emb, n_clusters=N_REGIMES)
    save_pickle(cluster_centers, args.cluster_center_path)

    cluster_datasets = {}
    for c in np.unique(labels):
        sample_ids = np.where(labels == c)[0].tolist()
        cluster_datasets[int(c)] = torch.utils.data.Subset(supervised_dataset, sample_ids)

    if args.train_regime_models:
        models = {}
        for c, ds in cluster_datasets.items():
            model = LSTMPredictor(
                input_dim=input_dim,
                hidden_dim=LSTM_HIDDEN_DIM,
                pred_horizon=PRED_HORIZON,
                num_layers=LSTM_NUM_LAYERS,
            )
            models[c] = train_predictor(model, ds)
        save_cluster_models(models, args.model_dir)
    else:
        models = load_all_cluster_models(
            N_REGIMES,
            input_dim,
            args.model_dir,
            hidden_dim=LSTM_HIDDEN_DIM,
            pred_horizon=PRED_HORIZON,
            device=device,
        )

    test_flows = load_pickle(args.test_data)
    all_pred_series = {}
    all_y_series = {}
    all_metrics = {}

    for new_flow_name in test_flows.keys():
        new_flow = {new_flow_name: test_flows[new_flow_name]}
        pred_series, y_series = predict_new_basin(
            new_flow,
            encoder,
            models,
            cluster_centers,
            mean_std,
            window_size=WINDOW_SIZE,
            step=STEP_SIZE,
            pred_horizon=PRED_HORIZON,
            device=device,
        )
        metrics = compute_metrics(y_series, pred_series)
        all_pred_series[new_flow_name] = pred_series
        all_y_series[new_flow_name] = y_series
        all_metrics[new_flow_name] = metrics
        print(new_flow_name, metrics)

    save_predictions_to_csv(all_pred_series, all_y_series, args.output_dir)
    metrics_df = save_metrics_to_csv(all_metrics, args.output_dir)
    all_nse_values = metrics_df["NSE"].to_numpy()
    print("Median NSE:", np.median(all_nse_values))
    print("Mean NSE:", np.mean(all_nse_values))
    print("Median RMSE:", metrics_df["RMSE"].median())
    print("Median MAE:", metrics_df["MAE"].median())


if __name__ == "__main__":
    main()
