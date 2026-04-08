import pickle

r = pickle.load(open("benchmark_results.pkl", "rb"))
names = [n for n in r if n != "_meta"]

print("=" * 70)
print(f"  {'Model':<20} {'Acc%':>8} {'F1':>8} {'Prec':>8} {'Rec':>8} {'Train(s)':>10} {'Inf(s)':>8}")
print("-" * 70)
for n in names:
    d = r[n]
    print(f"  {n:<20} {d['accuracy']*100:>7.1f}% {d['f1_weighted']:>8.4f} "
          f"{d['precision_weighted']:>8.4f} {d['recall_weighted']:>8.4f} "
          f"{d['train_time']:>10.1f} {d['inference_time_sec']:>8.2f}")
print("=" * 70)

# Conversion quality
conv = r.get("Converted SNN", {})
if conv.get("conversion_timesteps"):
    print("\nANN->SNN Conversion Quality:")
    for t, a in zip(conv["conversion_timesteps"], conv["conversion_accs"]):
        print(f"  T={t:>4} -> Accuracy={a*100:.1f}%")
    print(f"  ANN Baseline: {conv['ann_baseline_acc']*100:.1f}%")
