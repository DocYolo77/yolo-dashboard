"""Read data-only Nasdaq membership records; never execute downloaded code.

The public n100tickers YAML subset is deliberately parsed without general YAML
tags, object construction or an additional package dependency.
"""
from datetime import date
import hashlib
import json
from pathlib import Path
import re

import pandas as pd


def parse_book(path):
    book={'baseline':[],'events':{},'source':f'https://github.com/jmccarrell/n100tickers/blob/main/src/nasdaq_100_ticker_history/{path.name}',
          'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
    section=None;day=None;mode=None
    for raw in path.read_text(encoding='utf8').splitlines():
        line=raw.split('#',1)[0].rstrip()
        if not line.strip() or line.strip()=='---':continue
        if re.fullmatch(r'year: \d{4}',line):book['year']=int(line[-4:]);continue
        if line=='tickers_on_Jan_1:':section='baseline';continue
        if line=='changes:':section='events';continue
        match=re.fullmatch(r'  [\"\x27](\d{4}-\d{2}-\d{2})[\"\x27]:',line)
        if match and section=='events':
            day=match[1];date.fromisoformat(day)
            if day in book['events']:raise ValueError('Duplicate membership event date')
            book['events'][day]={'add':[],'remove':[]};mode=None;continue
        if line in ('    union:','    difference:') and day:
            mode='add' if 'union' in line else 'remove';continue
        match=re.fullmatch(r'\s*- ([A-Z0-9.]+)',line)
        if match:
            if section=='baseline':book['baseline'].append(match[1])
            elif day and mode:book['events'][day][mode].append(match[1])
            else:raise ValueError('Undeclared membership section')
            continue
        raise ValueError(f'Unsupported membership data line: {line[:80]}')
    if not book.get('year') or len(set(book['baseline']))!=len(book['baseline']):
        raise ValueError('Invalid membership year/baseline')
    return book


def load_books(root,start_year=2022,end_year=None):
    if end_year is None:
        years=[int(p.stem[-4:]) for p in Path(root).glob('n100-ticker-changes-????.yaml') if p.stem[-4:].isdigit()]
        if not years:raise ValueError('No archived membership data')
        end_year=max(years)
    books=[parse_book(Path(root)/f'n100-ticker-changes-{year}.yaml') for year in range(start_year,end_year+1)]
    previous=None
    for book in books:
        current=set(book['baseline'])
        if not 95<=len(current)<=110 or previous is not None and current!=previous:
            raise ValueError(f'Membership baseline discontinuity in {book["year"]}')
        for day,event in sorted(book['events'].items()):
            if int(day[:4])!=book['year']:raise ValueError('Event outside membership year')
            if not set(event['remove'])<=current or set(event['add'])&current:
                raise ValueError(f'Invalid membership transition on {day}')
            current-=set(event['remove']);current|=set(event['add'])
            if not 95<=len(current)<=110:raise ValueError('Implausible historical constituent count')
        previous=current
    return books


def membership_on(books,day):
    book=next((b for b in books if b['year']==int(day[:4])),None)
    if book is None:raise ValueError(f'No dated Nasdaq membership for {day}')
    result=set(book['baseline'])
    for effective,event in sorted(book['events'].items()):
        if effective>day:break
        result-=set(event['remove']);result|=set(event['add'])
    return result


def symbols(books):
    return sorted({s for book in books for s in [*book['baseline'],*(s for event in book['events'].values() for s in event['add'])]})


def mask(books,dates,columns):
    rows=[];known=set(columns)
    for day in dates:
        members=membership_on(books,str(day)[:10])
        if not members<=known:raise ValueError('Historical member lacks a price column')
        rows.append([s in members for s in columns])
    return pd.DataFrame(rows,index=dates,columns=columns)
