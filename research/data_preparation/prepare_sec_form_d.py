"""SEC Form D – data collection and initial EDA (project week 1).
Python 3.10+; pip install requests beautifulsoup4 "pandas>=2.0"
"""
from __future__ import annotations

import argparse
import re
import time
import zipfile
from pathlib import Path
from urllib.parse import urljoin

import pandas as pd
import requests
from bs4 import BeautifulSoup

PAGE = 'https://www.sec.gov/data-research/sec-markets-data/form-d-data-sets'
KEY = 'ACCESSIONNUMBER'
FIRST = '2010q1'
LAST = '2026q3'
QUARTER_RE = re.compile(r'(\d{4}q[1-4])', re.I)
TABLES = {
    'FORMDSUBMISSION': [KEY, 'FILE_NUM', 'FILING_DATE', 'SIC_CODE', 'SUBMISSIONTYPE',
                        'OVER100PERSONSFLAG', 'OVER100ISSUERFLAG'],
    'ISSUERS': [KEY, 'IS_PRIMARYISSUER_FLAG', 'ISSUER_SEQ_KEY', 'CIK', 'ENTITYNAME',
                'CITY', 'STATEORCOUNTRY', 'STATEORCOUNTRYDESCRIPTION', 'JURISDICTIONOFINC',
                'ENTITYTYPE', 'YEAROFINC_TIMESPAN_CHOICE', 'YEAROFINC_VALUE_ENTERED'],
    'OFFERING': [KEY, 'INDUSTRYGROUPTYPE', 'INVESTMENTFUNDTYPE', 'IS40ACT', 'REVENUERANGE',
                 'AGGREGATENETASSETVALUERANGE', 'FEDERALEXEMPTIONS_ITEMS_LIST', 'ISAMENDMENT',
                 'PREVIOUSACCESSIONNUMBER', 'SALE_DATE', 'YETTOOCCUR', 'MORETHANONEYEAR',
                 'ISEQUITYTYPE', 'ISDEBTTYPE', 'ISOPTIONTOACQUIRETYPE', 'ISSECURITYTOBEACQUIREDTYPE',
                 'ISPOOLEDINVESTMENTFUNDTYPE', 'ISTENANTINCOMMONTYPE', 'ISMINERALPROPERTYTYPE',
                 'ISOTHERTYPE', 'ISBUSINESSCOMBINATIONTRANS', 'MINIMUMINVESTMENTACCEPTED',
                 'TOTALOFFERINGAMOUNT', 'TOTALAMOUNTSOLD', 'TOTALREMAINING',
                 'HASNONACCREDITEDINVESTORS', 'NUMBERNONACCREDITEDINVESTORS',
                 'TOTALNUMBERALREADYINVESTED', 'SALESCOMM_DOLLARAMOUNT', 'FINDERSFEE_DOLLARAMOUNT',
                 'GROSSPROCEEDSUSED_DOLLARAMOUNT'],
    'RELATEDPERSONS': [KEY, 'RELATEDPERSON_SEQ_KEY', 'RELATIONSHIP_1', 'RELATIONSHIP_2', 'RELATIONSHIP_3'],
}
NUMERIC = ['YEAROFINC_VALUE_ENTERED', 'MINIMUMINVESTMENTACCEPTED', 'TOTALOFFERINGAMOUNT',
           'TOTALAMOUNTSOLD', 'TOTALREMAINING', 'NUMBERNONACCREDITEDINVESTORS',
           'TOTALNUMBERALREADYINVESTED', 'SALESCOMM_DOLLARAMOUNT', 'FINDERSFEE_DOLLARAMOUNT',
           'GROSSPROCEEDSUSED_DOLLARAMOUNT']


def quarters(first, last):
    if not re.fullmatch(r'\d{4}q[1-4]', first) or not re.fullmatch(r'\d{4}q[1-4]', last) or first > last:
        raise ValueError('Use quarters such as 2010q1 and 2026q3, in ascending order.')
    return [f'{y}q{q}' for y in range(int(first[:4]), int(last[:4])+1) for q in range(1,5)
            if first <= f'{y}q{q}' <= last]


def discover(session):
    r = session.get(PAGE, timeout=60)
    r.raise_for_status()
    result = {}
    for a in BeautifulSoup(r.text, 'html.parser').find_all('a', href=True):
        url = urljoin(PAGE, a['href'])
        match = QUARTER_RE.search(url)
        if match and url.lower().endswith('.zip') and url.startswith('https://www.sec.gov/'):
            result[match.group(1).lower()] = url
    if not result:
        raise RuntimeError('No quarterly archive links found on the SEC page.')
    return result


def cached_archives(folder):
    result = {}
    for p in sorted(folder.glob('*.zip')):
        m = QUARTER_RE.search(p.name)
        if m and zipfile.is_zipfile(p):
            result[m.group(1).lower()] = p
    return result


def download(session, url, dest):
    partial = dest.with_suffix('.zip.part')
    for attempt in range(3):
        try:
            # Sequential requests, well below SEC's published rate limit.
            time.sleep(1)
            with session.get(url, timeout=(20, 120), stream=True) as response:
                if response.status_code in (401, 403):
                    raise PermissionError('SEC access refused. Download archives in your browser and use --local-only.')
                response.raise_for_status()
                with partial.open('wb') as f:
                    for chunk in response.iter_content(256 * 1024):
                        if chunk:
                            f.write(chunk)
            with zipfile.ZipFile(partial) as z:
                bad = z.testzip()
                if bad:
                    raise ValueError(f'Corrupt member: {bad}')
            partial.replace(dest)
            return
        except PermissionError:
            partial.unlink(missing_ok=True)
            raise
        except (requests.RequestException, OSError, ValueError, zipfile.BadZipFile) as exc:
            partial.unlink(missing_ok=True)
            if attempt == 2:
                raise RuntimeError(f'Failed to download {url}') from exc
            time.sleep(5 * (attempt + 1))


def read_table(z, table):
    aliases = {table, 'FORMSUBMISSION'} if table == 'FORMDSUBMISSION' else {table}
    matches = [n for n in z.namelist() if Path(n).stem.upper() in aliases
               and Path(n).suffix.lower() in {'.txt', '.tsv'}]
    if len(matches) != 1:
        raise ValueError(f'{table}: expected one TXT/TSV, found {matches}')
    wanted = TABLES[table]
    with z.open(matches[0]) as f:
        df = pd.read_csv(f, sep='\t', dtype='string', encoding='utf-8-sig',
                         usecols=lambda c: c.strip().upper() in wanted,
                         keep_default_na=False, na_values=['', 'NULL', 'null'])
    df.columns = df.columns.str.strip().str.upper()
    required = {KEY}
    required |= {'FORMDSUBMISSION': {'FILING_DATE','SUBMISSIONTYPE'},
                 'ISSUERS': {'CIK','IS_PRIMARYISSUER_FLAG'},
                 'OFFERING': {'ISEQUITYTYPE','INDUSTRYGROUPTYPE','ISAMENDMENT'},
                 'RELATEDPERSONS': {'RELATEDPERSON_SEQ_KEY'}}[table]
    if required - set(df):
        raise ValueError(f'{table}: missing required columns {required-set(df)}')
    for c in set(wanted) - set(df):
        df[c] = pd.Series(pd.NA, index=df.index, dtype='string')
    return df[wanted]


def yes(s):
    return s.astype('string').str.strip().str.lower().isin(['true', '1', 'yes', 'y', 't'])


def no(s):
    return s.astype('string').str.strip().str.lower().isin(['false', '0', 'no', 'n', 'f'])


def unique_key(df, name):
    if df[KEY].isna().any() or df[KEY].duplicated().any():
        raise ValueError(f'{name}: missing or duplicate accession numbers; inspect source before merging.')
    return df


def merge_quarter(path, quarter):
    with zipfile.ZipFile(path) as z:
        sub = unique_key(read_table(z, 'FORMDSUBMISSION').drop_duplicates(), 'submissions')
        issuers = read_table(z, 'ISSUERS')
        # Avoid multiplying rows for co-issuers. No arbitrary issuer selection.
        issuer_count = issuers.groupby(KEY).size().rename('NUM_ISSUERS')
        primary = unique_key(issuers.loc[yes(issuers['IS_PRIMARYISSUER_FLAG'])].drop_duplicates(), 'primary issuers')
        primary = primary.drop(columns=['IS_PRIMARYISSUER_FLAG','ISSUER_SEQ_KEY'])
        off = unique_key(read_table(z, 'OFFERING').drop_duplicates(), 'offerings')
        people = read_table(z, 'RELATEDPERSONS').drop_duplicates(subset=[KEY,'RELATEDPERSON_SEQ_KEY'])
    roles = people[['RELATIONSHIP_1','RELATIONSHIP_2','RELATIONSHIP_3']].apply(lambda s: s.str.strip().str.lower())
    people = people.assign(NUM_RELATED_PERSONS=1,
                           NUM_EXECUTIVE_OFFICERS=roles.eq('executive officer').any(axis=1).astype(int),
                           NUM_DIRECTORS=roles.eq('director').any(axis=1).astype(int),
                           NUM_PROMOTERS=roles.eq('promoter').any(axis=1).astype(int))
    agg = people.groupby(KEY)[['NUM_RELATED_PERSONS','NUM_EXECUTIVE_OFFICERS','NUM_DIRECTORS','NUM_PROMOTERS']].sum()
    # Left joins retain incomplete declarations for the missing-data audit.
    df = (sub.merge(primary, on=KEY, how='left', validate='one_to_one')
          .merge(off, on=KEY, how='left', validate='one_to_one')
          .join(issuer_count, on=KEY).join(agg, on=KEY))
    df['SOURCE_QUARTER'] = quarter
    df['FILING_DATE'] = pd.to_datetime(df['FILING_DATE'], format='mixed', errors='coerce')
    df['CIK'] = df['CIK'].str.strip().str.replace(r'^0+', '', regex=True)
    df['CIK'] = df['CIK'].where(df['CIK'].str.fullmatch(r'\d{1,10}', na=False))
    for c in NUMERIC:
        df[c] = pd.to_numeric(df[c].str.strip().str.replace(',', '', regex=False), errors='coerce')
    return df


def eda(df, folder):
    folder.mkdir(parents=True, exist_ok=True)
    missing = pd.DataFrame({'column': df.columns, 'missing_count': df.isna().sum().values,
                            'missing_pct': (df.isna().mean()*100).round(2).values,
                            'dtype': df.dtypes.astype(str).values})
    missing.sort_values('missing_pct', ascending=False).to_csv(folder/'missing_values.csv', index=False)
    df['INDUSTRYGROUPTYPE'].value_counts(dropna=False).rename('count').to_csv(folder/'industry_counts.csv')
    df['SUBMISSIONTYPE'].value_counts(dropna=False).rename('count').to_csv(folder/'submission_types.csv')
    df['ISAMENDMENT'].value_counts(dropna=False).rename('count').to_csv(folder/'amendment_flags.csv')
    df['ISEQUITYTYPE'].value_counts(dropna=False).rename('count').to_csv(folder/'equity_flags.csv')
    df[NUMERIC].describe(percentiles=[.01,.25,.5,.75,.95,.99]).T.to_csv(folder/'numeric_summary.csv')
    df['FILING_DATE'].dt.year.value_counts(dropna=False).sort_index().rename('count').to_csv(folder/'filings_by_year.csv')
    # Provisional screen; unknown flags are not treated as explicit negatives.
    new = df['SUBMISSIONTYPE'].str.strip().str.upper().eq('D').fillna(False) & no(df['ISAMENDMENT'])
    equity = yes(df['ISEQUITYTYPE'])
    industry = df['INDUSTRYGROUPTYPE'].str.strip().str.lower()
    fund = (industry.str.contains('pooled investment|investment fund', regex=True, na=False)
            | yes(df['ISPOOLEDINVESTMENTFUNDTYPE']) | yes(df['IS40ACT'])
            | df['INVESTMENTFUNDTYPE'].str.strip().str.lower().isin(['hedge fund','private equity fund','venture capital fund','other investment fund']))
    candidate = df.loc[new & equity & ~fund & industry.notna() & df['CIK'].notna() & df['FILING_DATE'].notna()].copy()
    candidate['COMPANY_AGE'] = (candidate['FILING_DATE'].dt.year - candidate['YEAROFINC_VALUE_ENTERED']).where(lambda s: s.between(0,200))
    candidate.to_csv(folder/'equity_candidates.csv.gz', index=False, compression='gzip')
    summary = {'filings': len(df), 'columns': df.shape[1], 'unique_ciks': df['CIK'].nunique(),
               'missing_filing_dates': int(df['FILING_DATE'].isna().sum()),
               'date_min': str(df['FILING_DATE'].min()), 'date_max': str(df['FILING_DATE'].max()),
               'new_equity_candidate_filings': len(candidate), 'candidate_unique_ciks': candidate['CIK'].nunique(),
               'candidate_columns': candidate.shape[1]}
    # The full coverage check for labels is intentionally deferred to stage 2.
    pd.Series(summary, name='value').to_csv(folder/'summary.csv')
    print('\nINITIAL EDA\n' + pd.Series(summary).to_string())
    print('\nTop 15 missing columns:\n' + missing.sort_values('missing_pct', ascending=False).head(15).to_string(index=False))
    print('\nCandidate filters are provisional; no target or training dataset has been built.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--email', help='Your real contact email for SEC User-Agent (required if downloading).')
    parser.add_argument('--first', default=FIRST)
    parser.add_argument('--last', default=LAST)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[2]/'sec_form_d')
    parser.add_argument('--local-only', action='store_true', help='Only use ZIPs already in root/raw/.')
    args = parser.parse_args()
    wanted = quarters(args.first, args.last)
    raw, output = args.root/'raw', args.root/'output'
    raw.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    available = cached_archives(raw)
    missing = [q for q in wanted if q not in available]
    if missing and not args.local_only:
        if not args.email or '@' not in args.email:
            parser.error('Supply --email with your real contact address to download from SEC.')
        with requests.Session() as session:
            session.headers.update({'User-Agent': f'Academic ML research project {args.email}', 'Accept-Encoding': 'gzip, deflate'})
            links = discover(session)
            for i, q in enumerate(missing, 1):
                if q not in links:
                    raise RuntimeError(f'{q} missing from official SEC page.')
                dest = raw/f'{q}.zip'
                print(f'Download {i}/{len(missing)}: {q}', flush=True)
                download(session, links[q], dest)
                available[q] = dest
    absent = [q for q in wanted if q not in available]
    if absent:
        raise RuntimeError(f'Missing archives in {raw}: {absent}. No incomplete dataset generated.')
    frames = []
    manifest = []
    for i, q in enumerate(wanted, 1):
        df = merge_quarter(available[q], q)
        print(f'Merge {i}/{len(wanted)}: {q} – {len(df):,} filings', flush=True)
        frames.append(df)
        manifest.append({'quarter':q, 'archive':available[q].name, 'rows':len(df)})
    all_df = pd.concat(frames, ignore_index=True)
    del frames
    duplicate = all_df[KEY].duplicated(keep=False)
    if duplicate.any():
        all_df.loc[duplicate, [KEY,'SOURCE_QUARTER']].to_csv(output/'duplicate_accessions.csv', index=False)
        raise RuntimeError('Duplicate accessions across quarters: inspect duplicate_accessions.csv before continuing.')
    all_df.to_csv(output/'sec_filings_merged.csv.gz', index=False, compression='gzip')
    pd.DataFrame(manifest).to_csv(output/'archive_manifest.csv', index=False)
    eda(all_df, output)
    print(f'\nResults: {output.resolve()}')


if __name__ == '__main__':
    main()
