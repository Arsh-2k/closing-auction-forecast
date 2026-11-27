from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / 'data'
RAW_PATH = DATA_DIR / 'train.csv'
PREPROCESSED_PATH = DATA_DIR / 'optiver_preprocessed.csv'
FIG_M2 = ROOT / 'figures' / 'm2'
FIG_M3 = ROOT / 'figures' / 'm3'
RES_M2 = ROOT / 'results' / 'm2'
RES_M3 = ROOT / 'results' / 'm3'
MODELS_DIR = ROOT / 'models'
APP_DATA_DIR = ROOT / 'app' / 'data'
REPORTS_OUT = ROOT / 'reports' / 'out'

for folder in [DATA_DIR, FIG_M2, FIG_M3, RES_M2, RES_M3, MODELS_DIR, APP_DATA_DIR, REPORTS_OUT]:
    folder.mkdir(parents=True, exist_ok=True)

ORDER_BOOK = ['imbalance_ratio', 'liquidity_imbalance', 'spread', 'ref_price_dev', 'return_60s']
AUCTION = ['near_price_dev', 'far_price_dev']
MARKET = ['rel_imbalance', 'rel_return_60s', 'seconds_in_bucket']
FEATURES = ORDER_BOOK + AUCTION + MARKET

GROUPS = {'A: Order book': ORDER_BOOK, 'B: Auction': AUCTION, 'C: Market': MARKET}
FEATURE_SETS = {
    'A: Order book': ORDER_BOOK,
    'B: + Auction': ORDER_BOOK + AUCTION,
    'C: + Market': FEATURES,
}

SAVE_COLUMNS = ['stock_id', 'liquidity_tier', 'date_id'] + FEATURES + ['target']
TIER_ORDER = ['High', 'Mid', 'Low']
TIER_CODE = {'High': 0, 'Mid': 1, 'Low': 2}
EXPECTED_TIERS = {'High': [112, 45, 168], 'Mid': [89], 'Low': [143]}

SPLITS = {'70/30': 0.7, '80/20': 0.8}
CLIP_LOW, CLIP_HIGH = 0.01, 0.99
SEED = 42
N_JOBS = 4
BIG_MOVE_BPS = 5.0

XGB_M2 = {
    'n_estimators': 300,
    'max_depth': 4,
    'learning_rate': 0.05,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'objective': 'reg:absoluteerror',
    'tree_method': 'hist',
    'random_state': SEED,
}

CV_FOLDS = 4
CV_VAL_SHARE = 0.10
N_SEARCH = 40
N_SEARCH_LGBM = 20
EARLY_STOP = 100
MAX_TREES = 2000


def split_tag(split_name):
    return split_name.replace('/', '_')
