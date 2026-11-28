"""ETF-only Market Regime inputs, independent of the old stock selection."""
import json,math
from pathlib import Path

CONFIG=Path(__file__).resolve().parents[1]/'config/market_regime_etf.json'

def finite(x):return isinstance(x,(int,float)) and not isinstance(x,bool) and math.isfinite(x)

def build_inputs(groups,products,latest,config=None):
    config=config or json.loads(CONFIG.read_text(encoding='utf8'))
    themes=config.get('theme_symbols') or [g['primary'] for g in groups if g['category']==config['breadth_category']]
    market=[g['primary'] for g in groups if g['category']==config['momentum_category']]
    breadth={'basis':'primary_theme_etfs','symbols':themes,'total_etfs':len(themes)}
    for field,ma in [('pct_above_ema10','ema10'),('pct_above_ema20','ema20'),('pct_above_sma50','sma50')]:
        valid=[s for s in themes if finite(latest.get(s,{}).get('c')) and finite(latest.get(s,{}).get(ma)) and latest[s][ma]>0]
        breadth[field]=round(100*sum(latest[s]['c']>latest[s][ma] for s in valid)/len(themes),1) if themes and len(valid)==len(themes) else None
    breadth['score']=round(sum(breadth[k]*w for k,w in config['breadth_weights'].items()),1) if all(finite(breadth.get(k)) for k in config['breadth_weights']) else None
    momentum={'basis':'market_etfs','symbols':market,'total_etfs':len(market)}
    for h in config['momentum_horizons']:
        values=[products.get(s,{}).get('returns_pct',{}).get(h) for s in market]
        momentum['pct_positive_'+h]=round(100*sum(v>0 for v in values)/len(market),1) if market and all(finite(v) for v in values) else None
    values=[momentum['pct_positive_'+h] for h in config['momentum_horizons']]
    momentum['score']=round(sum(values)/len(values),1) if all(finite(v) for v in values) else None
    return {'breadth':breadth,'momentum':momentum,'methodology_id':config['methodology_id'],
            'weights':config['final_weights'],'breadth_weights':config['breadth_weights']}
