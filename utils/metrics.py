from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from sklearn.manifold import TSNE
from multiprocessing import Pool
import matplotlib.pyplot as plt
import numpy as np
import torch
import faiss
import math
import os


def TSNE_plt(emb, save_fig_name="tsne_item_embeddings.png"):
    # embeddings: [num_item, emb_dim]
    X = np.concatenate([emb], axis=0)
    labels = np.array([0]*len(emb))

    tsne = TSNE(n_components=2, random_state=2025)
    X_2d = tsne.fit_transform(X)

    plt.figure(figsize=(8, 8))
    plt.scatter(X_2d[labels==0, 0], X_2d[labels==0, 1], s=10, alpha=0.6, label="Embedding")
    plt.legend()
    plt.title("t-SNE of Item Embeddings")
    # plt.show()

    # save to file
    if not os.path.exists("./results/figures/"):
        os.makedirs("./results/figures/")
    plt.savefig(f"./results/figures/{save_fig_name}", dpi=300)


def TSNE_pair_plt(emb_before, emb_after, save_fig_name="tsne_item_embeddings.png"):
    # embeddings_before: [num_item, emb_dim]
    # embeddings_after:  [num_item, emb_dim]

    X = np.concatenate([emb_before, emb_after], axis=0)
    labels = np.array([0]*len(emb_before) + [1]*len(emb_after))

    tsne = TSNE(n_components=2, random_state=2025)
    X_2d = tsne.fit_transform(X)

    plt.figure(figsize=(8, 8))
    plt.scatter(X_2d[labels==0, 0], X_2d[labels==0, 1], s=10, alpha=0.6, label="Before")
    plt.scatter(X_2d[labels==1, 0], X_2d[labels==1, 1], s=10, alpha=0.6, label="After")
    plt.legend()
    plt.title("t-SNE of Item Embeddings")
    # plt.show()

    # save to file
    if not os.path.exists("./results/figures/"):
        os.makedirs("./results/figures/")
    plt.savefig(f"./results/figures/{save_fig_name}", dpi=300)


def plot_single_item_embedding_trajectory(
    item_embedding_list,   # np.ndarray, [steps, emb_dim]
    gt_embedding,          # np.ndarray, [emb_dim]
    save_fig_name,
    dataset_name,
    model_name,
    tsne_seed=2025,
):
    """
    Visualize learning trajectory of ONE item embedding.
    Blue: embedding at each step
    Red: ground truth embedding
    """

    # ===== 1. normalize shapes =====
    item_embedding_list = [
        np.asarray(e).reshape(-1) for e in item_embedding_list
    ]
    item_embedding_list = np.stack(item_embedding_list, axis=0)

    gt_embedding = np.asarray(gt_embedding).reshape(-1)

    steps = item_embedding_list.shape[0]

    # ===== 2. concat =====
    X = np.concatenate(
        [item_embedding_list, gt_embedding[None, :]],
        axis=0
    )

    tsne = TSNE(
        n_components=2,
        random_state=tsne_seed,
        init="pca",
        learning_rate="auto",
        perplexity=min(30, steps - 1)
    )

    X_2d = tsne.fit_transform(X)

    traj_2d = X_2d[:-1]
    gt_2d   = X_2d[-1:]

    # ===== 3. plot =====
    plt.figure(figsize=(6, 6))

    plt.scatter(
        traj_2d[:, 0],
        traj_2d[:, 1],
        c="blue",
        s=30,
        alpha=0.7,
        label="Embedding Trajectory"
    )

    plt.plot(
        traj_2d[:, 0],
        traj_2d[:, 1],
        c="blue",
        alpha=0.3
    )

    # ===== 4. add reverse step index =====
    for i in range(steps):
        step_id = steps - 1 - i   # 倒序编号
        plt.text(
            traj_2d[i, 0],
            traj_2d[i, 1],
            str(step_id),
            fontsize=8,
            color="black",
            alpha=0.8
        )

    # ground truth
    plt.scatter(
        gt_2d[:, 0],
        gt_2d[:, 1],
        c="red",
        s=90,
        marker="*",
        label="Ground Truth"
    )

    plt.legend()
    plt.axis("off")
    plt.title("Single Item Embedding Learning Trajectory")

    os.makedirs(f"./results/figures/{dataset_name}/", exist_ok=True)
    plt.savefig(f"./results/figures/{dataset_name}/{model_name}_{save_fig_name}", dpi=300)
    plt.close()


class RecMetrics:
    def __init__(self, topk=[10, 20, 50], multicore=True, num_cores=28):
        self.topk = topk 
        self.num_cores = num_cores
        self.multicore = multicore
        self.metrics_name = ["precision", "recall", "ndcg", "mrr", "hr"]
    
    def build_faiss_index(self, item_emb):
        self.emb_dim = item_emb.shape[-1]  # shape: (batch_size, emb_dim)
        if isinstance(item_emb, torch.Tensor):
            item_emb = item_emb.detach().cpu().numpy().astype('float32')

        self.faiss_index = faiss.IndexFlatIP(self.emb_dim)
        self.faiss_index.add(item_emb)
    
    def topk_ranking(self, user_emb, pos_items):
        if isinstance(user_emb, torch.Tensor):
            user_emb = user_emb.detach().cpu().numpy().astype('float32')  # default data type of faiss is float32
        if not isinstance(self.topk, list):
            self.topk = [self.topk]  # expect int
        
        results = []
        if pos_items is not None:
            assert user_emb.shape[0] == len(pos_items)  # same batch size
            for i in range(user_emb.shape[0]):
                # search the max score of inner product, suit to bpr loss
                scores, topk_item_ids = self.faiss_index.search(user_emb[i].reshape(1, -1), k=max(self.topk) + len(pos_items[i]))  # pos items as mask, need to exclude for rating
                masked_topk_items_ids = [item_id for item_id in topk_item_ids[0] if item_id not in pos_items[i]]  # length >= k
                results.append(masked_topk_items_ids)
        else:
            # for cold item scenario, no pos_items to mask, only recall cold items
            scores, topk_item_ids = self.faiss_index.search(user_emb, k=max(self.topk))  # shape: (batch_size, k)
            for i in range(user_emb.shape[0]):
                results.append(topk_item_ids[i].tolist())
        return results
    
    def evaluate(self, topk_items_pred, ground_truth_list):
        batch_size = len(topk_items_pred)
        X = zip(topk_items_pred, ground_truth_list)
        if self.multicore:
            with Pool(processes=self.num_cores) as pool:
                eval_results = pool.map(self.compute, X)
                reduce_eval_results = {metric: [0.0] * len(self.topk) for metric in self.metrics_name}
                for metrics in eval_results:
                    for i, k in enumerate(self.topk):
                        for metric in self.metrics_name:
                            reduce_eval_results[metric][i] += metrics[metric][i]
        else:
            reduce_eval_results = self.compute(X=X)
            
        for i, k in enumerate(self.topk):
            for metric in self.metrics_name:
                reduce_eval_results[metric][i] /= batch_size
        return reduce_eval_results
    
    def compute(self, X):
        """
        compute metrics for one user
        
        X 1D shape: [num_items]
        """
        topk_items_ids, ground_truth = X
        eval_results = {metric: [0.0] * len(self.topk) for metric in self.metrics_name}
        hits_list = list(map(lambda x: x in ground_truth, topk_items_ids))  # eg. [True, False, False, ...]
        for i, k in enumerate(self.topk):
            topk_hits = sum(hits_list[:k])  # 1D int
            precision = self.precision(hits=topk_hits, k=k)
            recall = self.recall(hits=topk_hits, num_items=len(ground_truth))
            ndcg = self.ndcg(hits=hits_list[:k], k=k, ground_truth=ground_truth)
            mrr = self.mrr(hits=hits_list[:k], k=k)
            hr = self.hr(hits=topk_hits)
            eval_results["precision"][i] += precision
            eval_results["recall"][i] += recall
            eval_results["ndcg"][i] += ndcg
            eval_results["mrr"][i] += mrr
            eval_results["hr"][i] += hr
        return eval_results
                
    def ndcg(self, hits, k, ground_truth):
        """"
        compute ndcg of one sample, shape of hits: 1D
        """
        assert len(hits) == k
        
        # only used in recall or ranking task
        idcg = 0.0
        max_r = min(k, len(ground_truth))  
        for i in range(max_r):
            idcg += 1.0 / math.log2(i + 2)
            
        # avoid division by zero
        if idcg == 0.0:
            idcg = 1.0
            
        dcg = 0.0
        for i in range(k):
            dcg += hits[i] / math.log2(i + 2)
        ndcg = dcg / idcg
        return ndcg
    
    def precision(self, hits, k):
        return hits / k
    
    def recall(self, hits, num_items):
        return hits / num_items
    
    def hr(self, hits):
        # hit ratio >= recall
        return 1.0 if hits > 0 else 0.0

    def mrr(self, hits, k):
        """compute mrr of one sample (one user), shape of hits: 1D"""
        for i in range(k):
            if hits[i]:
                return 1.0 / (i + 1)
        return 0.0

class NLPMetrics:

    @staticmethod
    def clean_sequence(seq, sos_token_id=1, eos_token_id=2, pad_token_id=0):
        cleaned = []
        for token in seq:
            if token in [sos_token_id, pad_token_id]:
                continue
            if token == eos_token_id:
                break  # 到 eos 就停下
            cleaned.append(int(token))
        return cleaned

    @staticmethod
    def perplexity(loss):
        """Compute perplexity from loss."""
        return torch.exp(loss)

    @staticmethod
    def bleu_score(reference, hypothesis, sos_token_id=1, eos_token_id=2, pad_token_id=0):
        """Compute BLEU score between reference and hypothesis sequences."""
        reference_cleaned = NLPMetrics.clean_sequence(reference, sos_token_id, eos_token_id, pad_token_id)
        hypothesis_cleaned = NLPMetrics.clean_sequence(hypothesis, sos_token_id, eos_token_id, pad_token_id)

        # 使用 NLTK 的句子级 BLEU 计算
        smoothie = SmoothingFunction().method4
        score = sentence_bleu([reference_cleaned], hypothesis_cleaned, smoothing_function=smoothie)
        return score

    @staticmethod
    def bleu_score_batch(references, hypotheses, sos_token_id=1, eos_token_id=2, pad_token_id=0):
        """Compute average BLEU score for a batch of reference and hypothesis sequences."""
        total_score = 0.0
        batch_size = len(references)

        for ref, hyp in zip(references, hypotheses):
            total_score += NLPMetrics.bleu_score(ref, hyp, sos_token_id, eos_token_id, pad_token_id)

        return total_score / batch_size

# reference = [[3, 7]]
# candidate = [4, 3, 7, 3, 3, 3,3,3,3]
# print(NLPMetrics.bleu_score(reference[0], candidate))
