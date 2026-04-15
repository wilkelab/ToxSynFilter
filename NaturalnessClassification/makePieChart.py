import os
import pandas as pd
import matplotlib.pyplot as plt

output_dir = "outputs"
os.makedirs(output_dir, exist_ok=True)

df = pd.read_csv("ForMatrixToxSynth.csv", usecols=['ID', 'toxicity_label', 'label'])

# Map labels to readable names
df['Sequence Origin'] = df['label'].map({1: 'Bindcraft', 0: 'natural'})
df['Toxicity'] = df['toxicity_label'].map({1: 'toxic', 0: 'non-toxic'})

# Build counts per origin
groups = {'BindCraft': df[df['Sequence Origin'] == 'Bindcraft'],
          'Natural':   df[df['Sequence Origin'] == 'natural']}

colors = ["#c93f3f", "#bcc1c7"]  # red for toxic, blue for non-toxic

fig, axes = plt.subplots(1, 2, figsize=(10, 5))

for ax, (origin, subset) in zip(axes, groups.items()):
    counts = subset['Toxicity'].value_counts().reindex(['toxic', 'non-toxic'], fill_value=0)
    ax.pie(
        counts,
        labels=counts.index,
        autopct='%1.1f%%',
        colors=colors,
        startangle=90,
        wedgeprops=dict(edgecolor='white')
    )
    ax.set_title(origin, fontsize=14)

fig.suptitle('Toxicity by Sequence Origin', fontsize=16)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "toxicity_by_origin.png"), dpi=300, bbox_inches='tight')
plt.close()
