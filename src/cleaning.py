"""Cleaning of the two danger-level datasets (Pérez-Guillén et al. 2022, NHESS 22, 2031).

The steps follow the "Cleaning decisions" in the summaries of notebooks/01_EDA.ipynb (tidy)
and notebooks/02_EDA_forecast.ipynb (forecast). Two optional steps follow the paper:

- paper_filter: remove "unlikely avalanche situations" (paper, Sect. 3.3): danger level 4 or higher
  with a 3-day new snow sum (HN72_24) below 30 cm or a snow depth (HS_meas) below 30 cm.
- drop_missing: remove rows with a missing feature value (paper, Sect. 3.2.1).

The paper's other filter (only stations above the forecast elevation, Sect. 3.3) is already applied
in both raw files: no row has elevation_station < elevation_th.

Usage:
    python src/cleaning.py                       # both datasets, paper filter on
    python src/cleaning.py --no-paper-filter     # keep the high-danger rows with little snow
    python src/cleaning.py --drop-missing        # also remove rows with missing features

    from cleaning import clean
    df, log = clean('tidy')
"""
import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'data' / 'raw'
PROCESSED = ROOT / 'data' / 'processed'
FILES = {'tidy': 'data_rf2_tidy.csv', 'forecast': 'data_rf1_forecast.csv'}

# columns removed, with the reason from the EDA summaries (columns absent in a file are skipped)
DROP_COLUMNS = {
    'Unnamed: 0': 'duplicate of the index',
    'Qg_mean': '100% empty (tidy)',
    'mAlbedo_mean': '100% empty (tidy)',
    'MS_Soil_Runoff_mean': '100% empty (tidy)',
    'TS3_mean': '100% empty (tidy)',
    'TS4_mean': '100% empty (tidy)',
    'zS5': 'always 0',
    'warnreg': "version number of the bulletin's region scheme, encodes time",
    'elevation_th': 'encodes level 1 in the forecast set, not used for modelling in the paper',
    'forecast_initial_date': 'always 17:00 on datum (forecast)',
    'forecast_end_date': 'always 17:00 the next day (forecast)',
    'TS0': 'missing per station and with shallow snow; discarded manually in the paper',
    'TS1': 'missing per station and with shallow snow; discarded manually in the paper',
    'TS2': 'missing per station and with shallow snow; discarded manually in the paper',
}

# identifiers and labels: everything else in the cleaned data is a feature
META = ['date', 'station_code', 'sector_id', 'elevation_station', 'set', 'dangerLevel']

# paper filter thresholds (cm)
MIN_HN72_24 = 30
MIN_SNOW_DEPTH = 30


def load_raw(name):
    return pd.read_csv(RAW / FILES[name])


def drop_duplicated_station_days(df):
    """Remove station-days listed more than once (tidy: BOV2 and FOU2 on 2010-04-16, with labels 1 and 2)."""
    return df[~df.duplicated(['datum', 'station_code'], keep=False)]


def drop_missing_elevation(df):
    """Tidy only: remove the 12 rows with missing elevation_th (2019-01-25, 2019-12-18).
    In the forecast set a missing elevation_th means level 1, so those rows are kept."""
    return df[df['elevation_th'].notna()]


def apply_paper_filter(df):
    """Remove rows at level 4 or 5 with HN72_24 < 30 cm or HS_meas < 30 cm (paper, Sect. 3.3)."""
    unlikely = df['dangerLevel'].ge(4) & (df['HN72_24'].lt(MIN_HN72_24) | df['HS_meas'].lt(MIN_SNOW_DEPTH))
    return df[~unlikely]


def drop_columns(df):
    return df.drop(columns=[c for c in DROP_COLUMNS if c in df.columns])


def transform(df):
    """dangerLevel as int with level 5 merged into 4; datum -> date (datetime)."""
    df = df.rename(columns={'datum': 'date'})
    df['date'] = pd.to_datetime(df['date'])
    df['dangerLevel'] = df['dangerLevel'].astype(int).clip(upper=4)
    return df.sort_values(['date', 'station_code']).reset_index(drop=True)


def clean(name, paper_filter=True, drop_missing=False):
    """Return the cleaned dataset and a table of the rows removed by each step."""
    df = load_raw(name)
    log = [('raw', len(df))]

    def step(label, func):
        nonlocal df
        df = func(df)
        log.append((label, len(df)))

    step('duplicated station-days', drop_duplicated_station_days)
    if name == 'tidy':
        step('missing elevation_th', drop_missing_elevation)
    if paper_filter:
        step('paper filter (level 4+ with little snow)', apply_paper_filter)
    step('drop columns', drop_columns)
    if drop_missing:
        features = [c for c in df.columns if c not in META + ['datum']]
        step('missing feature values', lambda d: d.dropna(subset=features))
    step('transform', transform)

    log = pd.DataFrame(log, columns=['step', 'rows'])
    log['removed'] = (-log['rows'].diff()).fillna(0).astype(int)
    return df, log


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--no-paper-filter', action='store_true', help='keep level 4+ rows with little snow')
    parser.add_argument('--drop-missing', action='store_true', help='remove rows with missing feature values')
    args = parser.parse_args()

    PROCESSED.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        df, log = clean(name, paper_filter=not args.no_paper_filter, drop_missing=args.drop_missing)
        out = PROCESSED / f'{name}_clean.csv'
        df.to_csv(out, index=False)
        print(f'\n{name}: {len(df):,} rows, {df.shape[1]} columns -> {out.relative_to(ROOT)}')
        print(log.to_string(index=False))
        print('set:', df['set'].value_counts().to_dict(), '| dangerLevel:', df['dangerLevel'].value_counts().sort_index().to_dict())


if __name__ == '__main__':
    main()
