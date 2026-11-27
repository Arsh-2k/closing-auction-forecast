import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt

BLUE = '#2F6DB5'
ORANGE = '#D9622B'
GREEN = '#2E8B57'
RED = '#C0392B'
GREY = '#8A8F98'
TIER_COLORS = {'High': BLUE, 'Mid': ORANGE, 'Low': GREEN}
MODEL_COLORS = {
    'Mean baseline': GREY,
    'Median baseline': '#B0B4BB',
    'Linear (M2)': '#7FA7D6',
    'Polynomial deg 2 (M2)': '#9B8AC4',
    'XGBoost untuned (M2)': ORANGE,
    'XGBoost tuned (M3)': BLUE,
    'LightGBM tuned (M3)': GREEN,
}

plt.rcParams.update({
    'figure.dpi': 110,
    'savefig.dpi': 150,
    'font.size': 10,
    'axes.titlesize': 12,
    'axes.titleweight': 'bold',
    'axes.labelsize': 10,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.grid': True,
    'grid.alpha': 0.25,
    'legend.frameon': False,
})


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    return path
