import random
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from torchmetrics.retrieval import RetrievalRecall, RetrievalNormalizedDCG
from usearch.index import Index

# ------------------------------------------------------------
# 0. Фиксация seed и конфигурация варианта
# ------------------------------------------------------------
SEED = 42
VARIANT = 6

VARIANTS = {
    6: dict(widths=(32, 64, 128), dim=64, batch=512, epochs=10,
            knn_k=10, ef=64, subset=5000, aug="base"),
}
CFG = VARIANTS[VARIANT]
print("Вариант:", VARIANT, "| CFG:", CFG)


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


set_seed()
torch.set_num_threads(4)

DEVICE = torch.device("cpu")

# ------------------------------------------------------------
# 1. Загрузка CIFAR-10 и сплиты без утечки
# ------------------------------------------------------------
raw_train = datasets.CIFAR10(root="data", train=True, download=True, transform=None)
test_set = datasets.CIFAR10(
    root="data", train=False, download=True, transform=transforms.ToTensor()
)


class WithTransform(torch.utils.data.Dataset):
    def __init__(self, base, transform):
        self.base = base
        self.transform = transform

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        img, y = self.base[i]
        return self.transform(img), y


eval_train = WithTransform(raw_train, transforms.ToTensor())

g = np.random.default_rng(SEED)
perm = g.permutation(len(raw_train))
n_probe = 10000
probe_idx = perm[:n_probe].tolist()
enc_idx = perm[n_probe:].tolist()
enc_idx = enc_idx[: CFG["subset"]]

probe_train_set = Subset(eval_train, probe_idx)
enc_pool_set = Subset(raw_train, enc_idx)  # PIL-изображения, метки не используются

print(f"enc_pool: {len(enc_idx)}, probe_train: {len(probe_idx)}, test: {len(test_set)}")

# ------------------------------------------------------------
# 2. PCA/SVD базлайн (только на train-сплите probe)
# ------------------------------------------------------------
def to_numpy_features(dataset):
    loader = DataLoader(dataset, batch_size=512, shuffle=False)
    xs, ys = [], []
    for xb, yb in loader:
        xs.append(xb.view(xb.size(0), -1))
        ys.append(yb)
    return torch.cat(xs).numpy(), torch.cat(ys).numpy()


X_probe_train, y_probe_train = to_numpy_features(probe_train_set)
X_test, y_test = to_numpy_features(test_set)

scaler = StandardScaler()
X_probe_train_scaled = scaler.fit_transform(X_probe_train)
X_test_scaled = scaler.transform(X_test)

pca = PCA(n_components=CFG["dim"], random_state=SEED)
X_probe_train_pca = pca.fit_transform(X_probe_train_scaled)
X_test_pca = pca.transform(X_test_scaled)

# L2-нормализация PCA-признаков
X_probe_train_pca = X_probe_train_pca / (np.linalg.norm(X_probe_train_pca, axis=1, keepdims=True) + 1e-12)
X_test_pca = X_test_pca / (np.linalg.norm(X_test_pca, axis=1, keepdims=True) + 1e-12)

# Linear probe на PCA
clf_pca = LogisticRegression(max_iter=1000, random_state=SEED, n_jobs=4)
clf_pca.fit(X_probe_train_pca, y_probe_train)
acc_pca_linear = clf_pca.score(X_test_pca, y_test)
print(f"[PCA] linear probe accuracy: {acc_pca_linear:.4f}")

# ------------------------------------------------------------
# 3. Контрастивный энкодер (SimCLR-подобный) для варианта 6
# ------------------------------------------------------------
class SmallCNNEncoder(nn.Module):
    def __init__(self, widths):
        super().__init__()
        w1, w2, w3 = widths
        self.net = nn.Sequential(
            nn.Conv2d(3, w1, 3, padding=1), nn.BatchNorm2d(w1), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(w1, w2, 3, padding=1), nn.BatchNorm2d(w2), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(w2, w3, 3, padding=1), nn.BatchNorm2d(w3), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )

    def forward(self, x):
        return self.net(x).flatten(1)


class ProjectionHead(nn.Module):
    def __init__(self, in_dim, proj_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, in_dim), nn.ReLU(),
            nn.Linear(in_dim, proj_dim),
        )

    def forward(self, x):
        return self.net(x)


class SimCLRModel(nn.Module):
    def __init__(self, widths, proj_dim):
        super().__init__()
        self.encoder = SmallCNNEncoder(widths)
        # ширина последнего слоя = widths[-1]
        self.projector = ProjectionHead(widths[-1], proj_dim)

    def forward(self, x):
        h = self.encoder(x)
        z = self.projector(h)
        return F.normalize(h, dim=1), F.normalize(z, dim=1)


def get_simclr_transform(aug="base"):
    if aug == "base":
        return transforms.Compose([
            transforms.RandomResizedCrop(32, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(0.4, 0.4, 0.4, 0.1),
            transforms.ToTensor(),
        ])
    raise ValueError(aug)


class ContrastiveAugDataset(torch.utils.data.Dataset):
    """Возвращает две независимые аугментации одного изображения."""
    def __init__(self, base_pil, transform):
        self.base = base_pil
        self.transform = transform

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        img, _ = self.base[i]  # метка игнорируется
        return self.transform(img), self.transform(img)


def info_nce_loss(z1, z2, temperature=0.5):
    B = z1.size(0)
    z = torch.cat([z1, z2], dim=0)  # (2B, d)
    sim = z @ z.t() / temperature
    mask = torch.eye(2 * B, dtype=torch.bool, device=z.device)
    sim = sim.masked_fill(mask, -9e15)
    # для i в первой половине положительный j = i + B, и наоборот
    targets = torch.cat([torch.arange(B, 2 * B), torch.arange(0, B)]).to(z.device)
    return F.cross_entropy(sim, targets)


# Данные для энкодера: без меток, две аугментации
simclr_base = WithTransform(raw_train, transform=None)  # сырые PIL для аугментаций
simclr_transform = get_simclr_transform(CFG["aug"])
simclr_dataset = ContrastiveAugDataset(
    Subset(raw_train, enc_idx), simclr_transform
)
simclr_loader = DataLoader(
    simclr_dataset, batch_size=CFG["batch"], shuffle=True, drop_last=True, num_workers=0
)

model = SimCLRModel(CFG["widths"], CFG["dim"]).to(DEVICE)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

model.train()
for epoch in range(CFG["epochs"]):
    total_loss = 0.0
    n_batches = 0
    for x1, x2 in simclr_loader:
        x1, x2 = x1.to(DEVICE), x2.to(DEVICE)
        _, z1 = model(x1)
        _, z2 = model(x2)
        loss = info_nce_loss(z1, z2, temperature=0.5)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        n_batches += 1
    print(f"[SimCLR] epoch {epoch+1:02d}/{CFG['epochs']} loss={total_loss / max(n_batches,1):.4f}")

# Проверка невырожденности представлений
model.eval()
with torch.no_grad():
    xb, _ = next(iter(DataLoader(probe_train_set, batch_size=256)))
    h, _ = model(xb.to(DEVICE))
    print(f"[Sanity] h mean={h.mean():.4f}, std={h.std():.4f}, norm mean={h.norm(dim=1).mean():.4f}")

# ------------------------------------------------------------
# 4. Извлечение признаков энкодера (frozen, eval, no_grad, L2)
# ------------------------------------------------------------
@torch.no_grad()
def extract_encoder_features(dataset):
    loader = DataLoader(dataset, batch_size=256, shuffle=False)
    feats, labels = [], []
    model.eval()
    for xb, yb in loader:
        xb = xb.to(DEVICE)
        h, _ = model(xb)
        feats.append(h.cpu())
        labels.append(yb)
    feats = torch.cat(feats, dim=0)
    feats = F.normalize(feats, dim=1, eps=1e-12)
    return feats.numpy(), torch.cat(labels).numpy()


X_probe_train_enc, y_probe_train_enc = extract_encoder_features(probe_train_set)
X_test_enc, y_test_enc = extract_encoder_features(test_set)

# Linear probe на энкодере
clf_enc = LogisticRegression(max_iter=1000, random_state=SEED, n_jobs=4)
clf_enc.fit(X_probe_train_enc, y_probe_train_enc)
acc_enc_linear = clf_enc.score(X_test_enc, y_test_enc)
print(f"[Encoder] linear probe accuracy: {acc_enc_linear:.4f}")

# ------------------------------------------------------------
# 5. kNN-проба (косинус) на PCA и на энкодере
# ------------------------------------------------------------
def knn_probe(X_train, y_train, X_test, y_test, k):
    # косинус = скалярное произведение для L2-нормализованных векторов
    sims = X_test @ X_train.T  # (N_test, N_train)
    topk_idx = np.argpartition(-sims, kth=k-1, axis=1)[:, :k]
    preds = []
    for i in range(X_test.shape[0]):
        neighbor_labels = y_train[topk_idx[i]]
        preds.append(np.bincount(neighbor_labels).argmax())
    return np.mean(np.array(preds) == y_test)


acc_pca_knn = knn_probe(X_probe_train_pca, y_probe_train, X_test_pca, y_test, CFG["knn_k"])
acc_enc_knn = knn_probe(X_probe_train_enc, y_probe_train_enc, X_test_enc, y_test_enc, CFG["knn_k"])
print(f"[PCA] kNN acc@{CFG['knn_k']}: {acc_pca_knn:.4f}")
print(f"[Encoder] kNN acc@{CFG['knn_k']}: {acc_enc_knn:.4f}")

# ------------------------------------------------------------
# 6. Retrieval-метрики на энкодере (retrieval_recall@k, nDCG@k)
# ------------------------------------------------------------
def retrieval_metrics(X_train, y_train, X_test, y_test, k):
    # Для retrieval галерея = train, запросы = test.
    # Считаем только на подмножестве для скорости.
    n_q = min(2000, X_test.shape[0])
    sims = X_test[:n_q] @ X_train.T  # (n_q, N_train)
    topk = np.argpartition(-sims, kth=k-1, axis=1)[:, :k]

    preds_list, target_list, index_list = [], [], []
    for i in range(n_q):
        retrieved_labels = y_train[topk[i]]
        for rank, lab in enumerate(retrieved_labels):
            preds_list.append(1.0 / (rank + 1))
            target_list.append(int(lab == y_test[i]))
            index_list.append(i)

    preds_t = torch.tensor(preds_list, dtype=torch.float)
    target_t = torch.tensor(target_list, dtype=torch.bool)
    index_t = torch.tensor(index_list, dtype=torch.long)

    recall_metric = RetrievalRecall(top_k=k)
    ndcg_metric = RetrievalNormalizedDCG(top_k=k)
    r = recall_metric(preds_t, target_t, indexes=index_t).item()
    ndcg = ndcg_metric(preds_t, target_t, indexes=index_t).item()
    return r, ndcg


ret_pca_r, ret_pca_ndcg = retrieval_metrics(
    X_probe_train_pca, y_probe_train, X_test_pca, y_test, CFG["knn_k"]
)
ret_enc_r, ret_enc_ndcg = retrieval_metrics(
    X_probe_train_enc, y_probe_train_enc, X_test_enc, y_test_enc, CFG["knn_k"]
)
print(f"[PCA] retrieval_recall@{CFG['knn_k']}={ret_pca_r:.4f}, nDCG={ret_pca_ndcg:.4f}")
print(f"[Encoder] retrieval_recall@{CFG['knn_k']}={ret_enc_r:.4f}, nDCG={ret_enc_ndcg:.4f}")

# ------------------------------------------------------------
# 7. USearch индекс и ann_recall@k
# ------------------------------------------------------------
# Галерея = train-признаки энкодера, запросы = test-признаки.
gallery = X_probe_train_enc.astype(np.float32)
queries = X_test_enc[:1000].astype(np.float32)  # 1000 запросов для latency/recall
gallery_labels = y_probe_train_enc
query_labels = y_test_enc[:1000]

# Точный поиск как эталон (косинус = максимальное скалярное произведение)
t_exact_start = time.perf_counter()
exact_sims = queries @ gallery.T
exact_topk = np.argpartition(-exact_sims, kth=CFG["knn_k"]-1, axis=1)[:, :CFG["knn_k"]]
t_exact = time.perf_counter() - t_exact_start
print(f"[Exact] time for {len(queries)} queries: {t_exact:.3f}s")

# Построение индекса USearch
t_build_start = time.perf_counter()
index = Index(
    ndim=gallery.shape[1],
    metric="cos",
    connectivity=16,
    expansion_add=128,
    expansion_search=CFG["ef"],
)
index.add(np.arange(len(gallery)), gallery)
t_build = time.perf_counter() - t_build_start
print(f"[USearch] build time: {t_build:.3f}s, size: {len(index)}")

# Поиск и ann_recall@k для нескольких expansion_search
print("\n[USearch] ann_recall@k sweep:")
for ef_search in [16, 32, 64, 128]:
    # Пересоздаём/переиспользуем индекс с нужным expansion_search
    index.expansion_search = ef_search
    t_q_start = time.perf_counter()
    matches = index.search(queries, CFG["knn_k"])
    t_q = time.perf_counter() - t_q_start
    latency_ms = t_q / len(queries) * 1000

    # ann_recall@k: доля пересечения с exact_topk
    recall_sum = 0.0
    for i in range(len(queries)):
        approx_keys = set(matches.keys[i])
        exact_keys = set(exact_topk[i].tolist())
        recall_sum += len(approx_keys & exact_keys) / len(exact_keys)
    ann_recall = recall_sum / len(queries)
    print(f"  ef={ef_search:3d} | ann_recall@{CFG['knn_k']}={ann_recall:.4f} | "
          f"latency={latency_ms:.3f} ms/query")

# ------------------------------------------------------------
# 8. Сводная таблица
# ------------------------------------------------------------
print("\n" + "=" * 70)
print("ИТОГОВАЯ ТАБЛИЦА (Вариант 6)")
print("=" * 70)
print(f"{'Метод':<25} {'Linear Probe':<15} {'kNN':<10} {'Retrieval R@k':<15} {'nDCG@k':<10}")
print("-" * 70)
print(f"{'PCA/SVD (d=64)':<25} {acc_pca_linear:<15.4f} {acc_pca_knn:<10.4f} {ret_pca_r:<15.4f} {ret_pca_ndcg:<10.4f}")
print(f"{'Contrastive Encoder':<25} {acc_enc_linear:<15.4f} {acc_enc_knn:<10.4f} {ret_enc_r:<15.4f} {ret_enc_ndcg:<10.4f}")
print("=" * 70)