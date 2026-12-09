"""Integrated Part 3 analysis of the supplied Part 1 and Part 2 networks."""
import argparse
from io import BytesIO
import itertools
import json
from pathlib import Path
import hashlib
from zipfile import ZipFile

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

LABELS = {'baseline_mar2025': 'March baseline', 'newark_atc_2025': 'Newark period',
          'faa_cuts_2025': 'FAA-cut period'}
PERIODS = list(LABELS)


def read_source(path):
    path = Path(path)
    if path.is_dir():
        files = {p.name: p.read_bytes() for p in path.iterdir() if p.is_file() and not p.name.startswith('.')}
    else:
        files = {}
        with ZipFile(path) as archive:
            for entry in archive.infolist():
                name = Path(entry.filename).name
                if entry.is_dir() or '__MACOSX' in Path(entry.filename).parts or name.startswith('.'):
                    continue
                if name in files:
                    raise ValueError(f'Duplicate filename in archive: {name}')
                files[name] = archive.read(entry)
    return files


def csv(files, name):
    if name not in files:
        raise ValueError(f'Missing archive member: {name}')
    return pd.read_csv(BytesIO(files[name]))


def stem(row):
    return f'{row.period}_{int(row.window_days)}d_lag{int(row.lag_hours)}'


def compare(a, b, ordered_a=None, ordered_b=None):
    pair = pd.concat([a.rename('score_a'), b.rename('score_b')], axis=1, join='inner').dropna()
    result = dict(n_airports=len(pair), spearman=np.nan, top10_overlap=np.nan,
                  top10_size_a=0, top10_size_b=0, top10_jaccard=np.nan,
                  ordered_top10_overlap=np.nan, status='too_few_airports')
    pair['rank_a'] = pair.score_a.rank(ascending=False, method='average')
    pair['rank_b'] = pair.score_b.rank(ascending=False, method='average')
    pair['rank_change'] = pair.rank_b - pair.rank_a
    if len(pair) < 3:
        return result, pair
    if pair.score_a.nunique() < 2 or pair.score_b.nunique() < 2:
        result['status'] = 'constant_scores'
        return result, pair
    first = set(pair.nlargest(min(10, len(pair)), 'score_a', keep='all').index)
    second = set(pair.nlargest(min(10, len(pair)), 'score_b', keep='all').index)
    result.update(spearman=pair.rank_a.corr(pair.rank_b), top10_overlap=len(first & second),
                  top10_size_a=len(first), top10_size_b=len(second),
                  top10_jaccard=len(first & second)/len(first | second), status='ok')
    if ordered_a is not None and ordered_b is not None:
        left = [x for x in ordered_a if x in pair.index][:10]
        right = [x for x in ordered_b if x in pair.index][:10]
        result['ordered_top10_overlap'] = len(set(left) & set(right))
    return result, pair


def pair_type(a, b):
    if a.period != b.period:
        return 'same_length_period' if a.window_days == b.window_days and a.lag_hours == b.lag_hours else 'different_length_reference'
    if a.window_days == b.window_days:
        return 'lag_sensitivity'
    if a.lag_hours == b.lag_hours:
        return 'window_sensitivity'
    return 'multiple_changes'


def audit_and_load(files, overview, out):
    rankings, tests, edges, audits, availability = {}, {}, {}, [], []
    for row in overview.itertuples(index=False):
        name = stem(row)
        rank = csv(files, f'rankings_{name}.csv').set_index('airport')
        test = csv(files, f'tests_{name}.csv')
        edge = csv(files, f'edges_{name}.csv')
        if rank.index.has_duplicates or test.duplicated(['source','target']).any() or edge.duplicated(['source','target']).any():
            raise ValueError(f'Duplicate airport or test pair: {name}')
        valid = np.isfinite(test.p_value) & np.isfinite(test.q_value)
        expected_edges = test[valid & test.q_value.le(.05)]
        expected_set = set(zip(expected_edges.source, expected_edges.target))
        actual_set = set(zip(edge.source, edge.target))
        pvalues = test.loc[valid, 'p_value'].to_numpy()
        order = np.argsort(pvalues)
        adjusted = np.empty(len(pvalues))
        if len(pvalues):
            adjusted[order] = np.minimum(1, np.minimum.accumulate(
                (pvalues[order]*len(pvalues)/np.arange(1,len(pvalues)+1))[::-1])[::-1])
        q_error = np.max(np.abs(adjusted-test.loc[valid,'q_value'])) if len(pvalues) else 0
        degrees = edge.groupby('source').size().reindex(rank.index, fill_value=0)
        incoming = edge.groupby('target').size().reindex(rank.index, fill_value=0)
        strength = edge.groupby('source').partial_r2.sum().reindex(rank.index, fill_value=0)
        good = (len(rank) == row.airports and len(test) == row.airports*(row.airports-1)
                and int(valid.sum()) == row.pairs_tested and len(edge) == row.significant_edges
                and expected_set == actual_set and np.allclose(rank.out_degree, degrees)
                and np.allclose(rank.in_degree, incoming)
                and np.allclose(rank.out_strength_partial_r2, strength)
                and np.isclose(rank.incoming_pagerank.sum(), 1) and q_error < 1e-10
                and np.isclose(row.network_density, len(edge)/len(test)))
        audits.append(dict(run=name, passed=good, attempted_pairs=len(test), tested_pairs=int(valid.sum()),
                           untestable_pairs=int((~valid).sum()), max_bh_q_error=q_error))
        if not good:
            raise ValueError(f'Part 2 integrity check failed: {name}')
        tested_out = test.loc[valid].groupby('source').size().reindex(rank.index, fill_value=0)
        tested_in = test.loc[valid].groupby('target').size().reindex(rank.index, fill_value=0)
        observed_n = test.loc[valid].groupby('source').n_obs.median().reindex(rank.index)
        rank['tested_out'] = tested_out
        rank['tested_in'] = tested_in
        rank['tested_out_fraction'] = tested_out/(len(rank)-1)
        rank['median_test_n_obs'] = observed_n
        for airport, value in rank.iterrows():
            availability.append(dict(run=name, period=row.period, window_days=row.window_days,
                                     lag_hours=row.lag_hours, airport=airport, **value.to_dict()))
        rankings[name], tests[name], edges[name] = rank, test, edge
    pd.DataFrame(audits).to_csv(out/'input_audit.csv',index=False)
    pd.DataFrame(availability).to_csv(out/'all_rankings_and_testability.csv',index=False)
    return rankings, tests, edges


def compare_networks(overview, rankings, tests, out):
    raw_rows, matched_rows, airport_rows = [], [], []
    for a, b in itertools.combinations(overview.itertuples(index=False), 2):
        within = a.period == b.period
        same_length = a.window_days == b.window_days and a.lag_hours == b.lag_hours
        reference_a = a.window_days == overview.loc[overview.period.eq(a.period),'window_days'].max() and a.lag_hours == 1
        reference_b = b.window_days == overview.loc[overview.period.eq(b.period),'window_days'].max() and b.lag_hours == 1
        if not (within or same_length or (reference_a and reference_b)):
            continue
        first, second = stem(a), stem(b)
        meta = dict(run_a=first, run_b=second, period_a=a.period, period_b=b.period,
                    window_a=a.window_days, window_b=b.window_days, lag_a=a.lag_hours,
                    lag_b=b.lag_hours, comparison=pair_type(a,b))
        r1, r2 = rankings[first], rankings[second]
        result, pair = compare(r1.out_degree, r2.out_degree,
                               r1.sort_values('out_rank').index, r2.sort_values('out_rank').index)
        raw_rows.append(dict(**meta, **result))
        for key,value in meta.items():
            pair[key] = value
        airport_rows.append(pair.reset_index())
        common = tests[first].merge(tests[second],on=['source','target'],suffixes=('_a','_b'),validate='one_to_one')
        common = common[np.isfinite(common.p_value_a) & np.isfinite(common.p_value_b)
                        & np.isfinite(common.q_value_a) & np.isfinite(common.q_value_b)].copy()
        common['edge_a'] = common.q_value_a.le(.05)
        common['edge_b'] = common.q_value_b.le(.05)
        counts = common.groupby('source').agg(degree_a=('edge_a','sum'),degree_b=('edge_b','sum'),
                                              common_targets=('target','size'))
        adjusted, _ = compare(counts.degree_a,counts.degree_b)
        link_rates, _ = compare(counts.degree_a/counts.common_targets, counts.degree_b/counts.common_targets)
        union = (common.edge_a | common.edge_b).sum()
        intersection = (common.edge_a & common.edge_b).sum()
        matched_rows.append(dict(**meta, **adjusted, common_test_pairs=len(common),
                                 link_rate_spearman=link_rates['spearman'],
                                 matched_edge_jaccard=intersection/union if union else np.nan))
    raw = pd.DataFrame(raw_rows)
    raw.to_csv(out/'network_comparisons.csv',index=False)
    pd.DataFrame(matched_rows).to_csv(out/'matched_test_comparisons.csv',index=False)
    pd.concat(airport_rows,ignore_index=True).to_csv(out/'airport_rank_changes.csv',index=False)
    return raw


def volume_analysis(summary, overview, rankings, out):
    correlations, adjusted_rows, models, top_tables = [], [], [], []
    for row in overview.itertuples(index=False):
        # The supplied operational summary is for each period's maximum window.
        if not (summary.period.eq(row.period) & summary.window_days.eq(row.window_days)).any():
            continue
        r=rankings[stem(row)]
        v=summary[summary.period.eq(row.period) & summary.window_days.eq(row.window_days)].set_index('airport')
        paired=r.join(v[['completed_per_day','completed_flights','cancel_rate','weighted_mean_dep_delay_min']],how='inner')
        result, _ = compare(paired.out_degree,paired.completed_per_day,
                             r.sort_values('out_rank').index, v.sort_values('completed_per_day',ascending=False).index)
        full=paired[paired.tested_out.eq(row.airports-1)]
        strict,_=compare(full.out_degree,full.completed_per_day)
        correlations.append(dict(run=stem(row),period=row.period,window_days=row.window_days,
                                 lag_hours=row.lag_hours,**result,
                                 complete_test_airports=len(full), complete_test_spearman=strict['spearman']))
        eligible=paired.completed_per_day.gt(0) & paired.completed_per_day.notna()
        x=np.column_stack([np.ones(int(eligible.sum())),np.log(paired.loc[eligible,'completed_per_day'])])
        y=paired.loc[eligible,'out_degree'].to_numpy()
        beta=np.linalg.lstsq(x,y,rcond=None)[0]
        fitted=x@beta
        residual=y-fitted
        tss=np.sum((y-y.mean())**2)
        models.append(dict(run=stem(row),intercept=beta[0],log_volume_coefficient=beta[1],
                           r_squared=1-np.sum(residual**2)/tss if tss else np.nan,n_airports=len(y)))
        adjusted=paired.loc[eligible].copy()
        adjusted['fitted_out_degree']=fitted
        adjusted['volume_adjusted_score']=residual
        adjusted['adjusted_rank']=adjusted.volume_adjusted_score.rank(ascending=False,method='average')
        adjusted['run']=stem(row)
        adjusted_rows.append(adjusted.reset_index())
        if row.lag_hours==1 and row.window_days == overview.loc[overview.period.eq(row.period),'window_days'].max():
            top=r.sort_values('out_rank').head(10).join(v[['completed_per_day']])
            top['volume_rank']=v.completed_per_day.rank(ascending=False,method='average').reindex(top.index)
            top['period']=row.period
            top_tables.append(top.reset_index())
    correlations=pd.DataFrame(correlations)
    correlations.to_csv(out/'traffic_rank_comparisons.csv',index=False)
    adjusted=pd.concat(adjusted_rows,ignore_index=True)
    adjusted.to_csv(out/'volume_adjusted_airport_scores.csv',index=False)
    pd.DataFrame(models).to_csv(out/'volume_adjustment_models.csv',index=False)
    pd.concat(top_tables,ignore_index=True).to_csv(out/'reference_top_airports.csv',index=False)
    return correlations,adjusted


def consensus_networks(overview,tests,out):
    edges, nodes=[] ,[]
    for period,group in overview.groupby('period',sort=False):
        frames=[]
        for row in group.itertuples(index=False):
            t=tests[stem(row)].copy()
            t['tested']=np.isfinite(t.p_value) & np.isfinite(t.q_value)
            t['edge']=t.tested & t.q_value.le(.05)
            frames.append(t[['source','target','tested','edge']])
        combined=pd.concat(frames,ignore_index=True).groupby(['source','target']).agg(
            tested_settings=('tested','sum'), significant_settings=('edge','sum')).reset_index()
        combined['n_settings']=len(group)
        combined['support_all_settings']=combined.significant_settings/len(group)
        combined['support_tested_settings']=combined.significant_settings/combined.tested_settings.replace(0,np.nan)
        combined['consensus_50pct']=combined.support_all_settings.ge(.5)
        combined['period']=period
        edges.append(combined)
        accepted=combined[combined.consensus_50pct]
        airports=sorted(set(combined.source)|set(combined.target))
        for airport in airports:
            nodes.append(dict(period=period,airport=airport,
                              consensus_out_degree=int(accepted.source.eq(airport).sum()),
                              consensus_in_degree=int(accepted.target.eq(airport).sum())))
    pd.concat(edges,ignore_index=True).to_csv(out/'edge_support_across_settings.csv',index=False)
    pd.DataFrame(nodes).to_csv(out/'consensus_airport_scores.csv',index=False)


def operational_data(hourly,overview,provided,out):
    df=pd.read_parquet(hourly)
    df['hour_utc']=pd.to_datetime(df.hour_utc,utc=True)
    if df.duplicated(['Origin','hour_utc']).any():
        raise ValueError('Duplicate raw airport-hour keys')
    cohort=set(provided.airport)
    df=df[df.Origin.isin(cohort)].copy()
    covered=df.source_covered.fillna(False) & df.counts_complete.fillna(False)
    for column,new in [('n_scheduled','scheduled'),('n_cancelled','cancelled'),('n_completed','completed')]:
        df[new]=df[column].where(covered).astype(float)
    delay_ok=covered & df.n_dep_delay_valid.gt(0) & np.isfinite(df.mean_dep_delay)
    df['delay_n']=df.n_dep_delay_valid.where(delay_ok).astype(float)
    df['delay_sum']=df.mean_dep_delay*df.delay_n
    df['covered']=covered.astype(int)
    df['date_utc']=df.hour_utc.dt.floor('D')
    intervals=overview.drop_duplicates(['period','window_days'])
    operations,airports,daily,checks=[],[],[],[]
    for row in intervals.itertuples(index=False):
        start=pd.Timestamp(row.start_utc,tz='UTC')
        end=pd.Timestamp(row.end_utc_inclusive,tz='UTC')+pd.Timedelta(days=1)
        x=df[df.hour_utc.ge(start) & df.hour_utc.lt(end)]
        totals=x[['scheduled','cancelled','completed','delay_n','delay_sum','covered']].sum(min_count=1)
        operations.append(dict(period=row.period,window_days=row.window_days,start_utc=start,
            end_utc_exclusive=end,scheduled_flights=totals.scheduled,completed_flights=totals.completed,
            completed_per_day=totals.completed/row.window_days,cancelled_flights=totals.cancelled,
            cancel_rate=totals.cancelled/totals.scheduled if totals.scheduled>0 else np.nan,
            weighted_mean_dep_delay_min=totals.delay_sum/totals.delay_n if totals.delay_n>0 else np.nan,
            valid_delay_flights=totals.delay_n,count_coverage=totals.covered/(row.window_days*24*len(cohort))))
        grouped=x.groupby('Origin')[['scheduled','cancelled','completed','delay_n','delay_sum','covered']].sum(min_count=1)
        for airport,values in grouped.iterrows():
            airports.append(dict(period=row.period,window_days=row.window_days,airport=airport,
                scheduled_flights=values.scheduled,completed_flights=values.completed,
                completed_per_day=values.completed/row.window_days,cancel_rate=values.cancelled/values.scheduled if values.scheduled>0 else np.nan,
                weighted_mean_dep_delay_min=values.delay_sum/values.delay_n if values.delay_n>0 else np.nan,
                valid_delay_flights=values.delay_n,covered_hours=values.covered))
        for date,group in x.groupby('date_utc'):
            total=group[['scheduled','cancelled','completed','delay_n','delay_sum','covered']].sum(min_count=1)
            daily.append(dict(period=row.period,window_days=row.window_days,date_utc=date,
                completed_flights=total.completed,scheduled_flights=total.scheduled,
                cancel_rate=total.cancelled/total.scheduled if total.scheduled>0 else np.nan,
                weighted_mean_dep_delay_min=total.delay_sum/total.delay_n if total.delay_n>0 else np.nan))
    airports=pd.DataFrame(airports)
    matched=provided.merge(airports,on=['period','window_days','airport'],suffixes=('_provided','_raw'),validate='one_to_one')
    for field in ['scheduled_flights','completed_flights','completed_per_day','cancel_rate','weighted_mean_dep_delay_min','covered_hours']:
        difference=(matched[field+'_provided']-matched[field+'_raw']).abs()
        passed=np.allclose(matched[field+'_provided'],matched[field+'_raw'],equal_nan=True,rtol=1e-8,atol=1e-7)
        checks.append(dict(field=field,passed=passed,max_absolute_difference=difference.max()))
    pd.DataFrame(checks).to_csv(out/'hourly_summary_validation.csv',index=False)
    if not all(item['passed'] for item in checks):
        raise ValueError('Hourly data differs from final Part 2 period summaries. See hourly_summary_validation.csv')
    pd.DataFrame(operations).to_csv(out/'period_operations_all_windows.csv',index=False)
    airports.to_csv(out/'airport_operations_all_windows.csv',index=False)
    pd.DataFrame(daily).to_csv(out/'daily_operations.csv',index=False)
    return pd.DataFrame(operations),df


def figures(overview,stability,summary,rankings,operations,out):
    figdir=out/'figures';figdir.mkdir(exist_ok=True)
    colors=['#345b80','#bc653d','#5c8466']
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,all_axes=plt.subplots(1,4,figsize=(13,3.8),gridspec_kw={'width_ratios':[1,1,1,.045]})
    axes=all_axes[:3]
    for ax,period,color in zip(axes,PERIODS,colors):
        subset=stability[stability.period.eq(period)]
        matrix=subset.pivot(index='window_days',columns='lag_hours',values='spearman_out_degree')
        image=ax.imshow(matrix.to_numpy(),vmin=-1,vmax=1,cmap='coolwarm',aspect='auto')
        ax.set_xticks(range(len(matrix.columns)),matrix.columns)
        ax.set_yticks(range(len(matrix.index)),matrix.index)
        ax.set(xlabel='Maximum lag (hours)',ylabel='Window days',title=LABELS[period])
        for i,j in itertools.product(range(len(matrix)),range(len(matrix.columns))):
            ax.text(j,i,f'{matrix.iloc[i,j]:.2f}',ha='center',va='center')
    fig.colorbar(image,cax=all_axes[3],label='Spearman rho')
    fig.tight_layout(pad=1.3)
    fig.savefig(figdir/'ranking_sensitivity.png',dpi=200,bbox_inches='tight');plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(12,3.6))
    for ax,period,color in zip(axes,PERIODS,colors):
        for lag,group in overview[overview.period.eq(period)].groupby('lag_hours'):
            group=group.sort_values('window_days');ax.plot(group.window_days,group.significant_edges,'o-',label=f'Lag {lag}')
        ax.set(xlabel='Window days',ylabel='Significant edges',title=LABELS[period]);ax.legend(fontsize=8)
    fig.tight_layout();fig.savefig(figdir/'network_sizes.png',dpi=200);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(12,3.8))
    for ax,period,color in zip(axes,PERIODS,colors):
        v=summary[summary.period.eq(period)].set_index('airport');w=int(v.window_days.iloc[0])
        r=rankings[f'{period}_{w}d_lag1'];pair=r.join(v[['completed_per_day']])
        corr=pair.out_degree.rank().corr(pair.completed_per_day.rank())
        ax.scatter(np.log(pair.completed_per_day),pair.out_degree,s=22,color=color,alpha=.8)
        labels=set(r.sort_values('out_rank').head(3).index)|{'EWR'}
        for airport in labels:
            ax.annotate(airport,(np.log(pair.loc[airport,'completed_per_day']),pair.loc[airport,'out_degree']),fontsize=8,xytext=(3,3),textcoords='offset points')
        ax.set(xlabel='Log completed flights per day',ylabel='Out-degree',title=f'{LABELS[period]} (rho={corr:.2f})')
    fig.tight_layout();fig.savefig(figdir/'traffic_and_predictive_rank.png',dpi=200);plt.close(fig)
    ewr=summary[summary.airport.eq('EWR')].set_index('period').loc[PERIODS]
    fig,axes=plt.subplots(1,3,figsize=(11,3.7))
    for ax,field,title in zip(axes,['completed_per_day','weighted_mean_dep_delay_min','cancel_rate'],
        ['EWR completed flights per day','EWR mean departure delay (min)','EWR cancellation rate (%)']):
        values=ewr[field]*(100 if field=='cancel_rate' else 1)
        ax.bar(range(3),values,color=colors);ax.set_xticks(range(3),[LABELS[p] for p in PERIODS],rotation=18,ha='right');ax.set_title(title,fontsize=10)
    fig.tight_layout();fig.savefig(figdir/'ewr_operations.png',dpi=200);plt.close(fig)
    if operations is not None:
        ref=operations.merge(summary[['period','window_days']].drop_duplicates(),on=['period','window_days']).set_index('period').loc[PERIODS]
        fig,axes=plt.subplots(1,3,figsize=(12,3.7))
        for ax,field,title in zip(axes,['completed_per_day','weighted_mean_dep_delay_min','cancel_rate'],
            ['Cohort completed flights per day','Flight-weighted departure delay (min)','Cohort cancellation rate (%)']):
            ax.bar(range(3),ref[field]*(100 if field=='cancel_rate' else 1),color=colors)
            ax.set_xticks(range(3),[LABELS[p] for p in PERIODS],rotation=18,ha='right');ax.set_title(title,fontsize=10)
        fig.tight_layout();fig.savefig(figdir/'cohort_operations.png',dpi=200);plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',default='results_granger.zip')
    parser.add_argument('--hourly',help='Optional original hourly Parquet for weighted cohort and daily operations')
    parser.add_argument('--physical',default='physical_network.zip')
    parser.add_argument('--out',default='part3_results')
    args=parser.parse_args()
    out=Path(args.out)
    if out.exists() and any(out.iterdir()):
        parser.error('Choose a new, empty output directory')
    out.mkdir(parents=True,exist_ok=True)
    files=read_source(args.results)
    overview=csv(files,'network_overview.csv');summary=csv(files,'airport_period_summary.csv')
    stability=csv(files,'sensitivity_stability.csv')
    if set(overview.period) != set(PERIODS):
        raise ValueError('Expected the three final Part 2 periods; update labels explicitly for other studies')
    if overview.duplicated(['period','window_days','lag_hours']).any():
        raise ValueError('Duplicate network settings')
    for name in ['network_overview.csv','airport_period_summary.csv','sensitivity_stability.csv','README_results.txt']:
        (out/('source_'+name)).write_bytes(files[name])
    rankings,tests,edges=audit_and_load(files,overview,out)
    sensitivity_checks=[]
    for row in stability.itertuples(index=False):
        current=rankings[f'{row.period}_{int(row.window_days)}d_lag{int(row.lag_hours)}']
        reference=rankings[f'{row.period}_{int(row.reference_window_days)}d_lag{int(row.reference_lag)}']
        rho=current.out_degree.rank().corr(reference.out_degree.rank())
        overlap=len(set(current.sort_values('out_rank').head(int(row.top_k)).index) &
                    set(reference.sort_values('out_rank').head(int(row.top_k)).index))
        passed=np.isclose(rho,row.spearman_out_degree) and overlap==row.top_k_overlap_count
        sensitivity_checks.append(dict(period=row.period,window_days=row.window_days,
                                       lag_hours=row.lag_hours,passed=passed))
    pd.DataFrame(sensitivity_checks).to_csv(out/'supplied_stability_validation.csv',index=False)
    if not all(item['passed'] for item in sensitivity_checks):
        raise ValueError('Supplied stability summary differs from supplied rankings')
    comparisons=compare_networks(overview,rankings,tests,out)
    consensus_networks(overview,tests,out)
    operations=None;df=None
    if args.hourly:
        operations,df=operational_data(args.hourly,overview,summary,out)
    volume_summary=pd.read_csv(out/'airport_operations_all_windows.csv') if operations is not None else summary
    correlations,adjusted=volume_analysis(volume_summary,overview,rankings,out)
    figures(overview,stability,summary,rankings,operations,out)
    physical=read_source(args.physical)
    from physical_comparison import integrate
    integrate(physical,overview,rankings,tests,adjusted,out)
    provenance=dict(arguments=vars(args),input_sha256={k:hashlib.sha256(v).hexdigest() for k,v in files.items() if k.endswith(('.csv','.txt'))},
                    physical_sha256={k:hashlib.sha256(v).hexdigest() for k,v in physical.items() if k.endswith(('.csv','.txt','.pdf'))},
                    supplied_periods=PERIODS,n_networks=len(overview),
                    primary_rank_definition='Supplied out_degree, Spearman average ranks; source out_rank for ordered top 10',
                    matched_analysis='Successful shared directed-pair universe; original q values retained',
                    consensus='Descriptive frequency across nested, dependent settings; support >= 0.5 of all settings')
    (out/'analysis_provenance.json').write_text(json.dumps(provenance,indent=2),encoding='utf-8')
    from write_report import write_report
    write_report(out)
    print(f'Part 3 complete: {out.resolve()}',flush=True)


if __name__=='__main__':
    main()
