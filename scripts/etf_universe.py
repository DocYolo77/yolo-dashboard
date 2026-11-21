"""The approved original 92 reference products, independent of legacy baskets."""
import json
from pathlib import Path
import re

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / 'config/etf_universe.json'


def load_universe(path=DEFAULT_CONFIG):
    config=json.loads(Path(path).read_text(encoding='utf-8'))
    groups=config['groups']
    ids=[g['id'] for g in groups]
    categories={c['id']:c['expected_products'] for c in config['categories']}
    symbols=[s for g in groups for s in [g['primary'],*g['comparisons']]]
    if len(ids)!=len(set(ids)) or len(symbols)!=len(set(symbols)):
        raise ValueError('Duplicate ETF group or reference product')
    if len(symbols)!=92 or any(not re.fullmatch(r'[A-Z][A-Z0-9.\-]*',s) for s in symbols):
        raise ValueError('The approved selection must contain 92 distinct safe tickers')
    if any(g['category'] not in categories for g in groups):
        raise ValueError('Unknown ETF category')
    for category,count in categories.items():
        if sum(1+len(g['comparisons']) for g in groups if g['category']==category)!=count:
            raise ValueError('ETF category count differs from approved selection')
    if config['selection_id']!='original-92-v1' or config['benchmark']!='SPY':
        raise ValueError('Unexpected ETF selection')
    return config


def reference_symbols(path=DEFAULT_CONFIG):
    return {s for g in load_universe(path)['groups'] for s in [g['primary'],*g['comparisons']]}
