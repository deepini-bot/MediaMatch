# Results summary (auto-generated)

Data: 94,443 ratings, 917 users, 937 items,
sparsity 92.26%. 

## Ranking (test period, K=10)
```
                       model  precision@10  recall@10  ndcg@10  hit_rate@10  coverage  avg_log_popularity   gini  n_eval_users
                  Popularity        0.0734     0.0706   0.0949       0.3991    0.0779              5.5324 0.9770           877
            Content (genres)        0.0198     0.0170   0.0215       0.1562    0.8783              3.0950 0.5762           877
                 ALS (Spark)        0.0904     0.1181   0.1172       0.5325    0.6307              4.5763 0.7325           877
 Hybrid (ALS + 0.25 content)        0.0911     0.1168   0.1181       0.5177    0.6339              4.5490 0.7325           877
Hybrid + debias (lambda=0.1)        0.0870     0.1132   0.1149       0.4983    0.6809              4.4457 0.6968           877
```

- Hybrid vs popularity baseline: **+24.4% NDCG@10**
- Debiasing (lambda=0.1): **+7.4% catalog coverage**, -2.8% NDCG@10,
  2.3% lower average recommended-item popularity
- Spark ALS trained on 39,530 interactions in 17.49 s

## Engagement prediction (test period)
- AUC **0.766** vs 0.720 for the item-like-rate baseline (+4.6 pts)
- F1 0.718, accuracy 0.684, log-loss 0.601
- Top features: u_mean, als_score, u_pos, i_pos, content_score

## Resume bullets (check every number before using it)
- Built an end-to-end recommendation and engagement-prediction pipeline on 0.1M MovieLens ratings using PySpark ALS, a genre content model and LightGBM; the hybrid improved NDCG@10 by 24% over a popularity baseline and the engagement model reached AUC 0.77 on a time-based holdout.
- Reduced popularity bias with a re-ranking step, raising catalog coverage by 7% for a 2.8% NDCG@10 change; served recommendations through a FastAPI service with Docker, pytest and GitHub Actions CI.
