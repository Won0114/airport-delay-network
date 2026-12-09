"""Compare the supplied physical and Granger networks on shared airports."""
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from part3_analysis import compare, csv, stem

# Period labels and nominal dates are from the supplied Part 1 README.
CROSS_PERIODS = {
    'baseline_mar2025': ('normal', 'contextual', '906 labeled normal days across the study'),
    'newark_atc_2025': ('newark_atc_outage', 'overlapping', '2025-04-28 to 2025-05-31'),
    'faa_cuts_2025': ('shutdown_flight_cuts', 'same_nominal_dates', '2025-11-07 to 2025-11-17'),
}
EVENTS = ['crowdstrike_it_outage', 'newark_atc_outage',
          'shutdown_other_days', 'shutdown_flight_cuts']
METRICS = ['departures_per_day', 'route_out_degree', 'route_betweenness',
           'delay_out_per_day', 'upstream_pagerank', 'volume_adjusted',
           'delay_out_per_turnaround']
SHORT_LABELS = {
    'normal': 'Normal', 'weather': 'Weather', 'crowdstrike_it_outage': 'CrowdStrike',
    'newark_atc_outage': 'Newark', 'shutdown_other_days': 'Other shutdown',
    'shutdown_flight_cuts': 'FAA cuts',
}


def load_physical(files, out):
    tables = {}
    for name in files:
        match = re.fullmatch(r'physical_(.+)_airports\.csv', name)
        if match:
            table = csv(files, name).set_index('airport')
            if table.index.has_duplicates or not set(METRICS).issubset(table.columns):
                raise ValueError(f'Invalid airport score table: {name}')
            tables[match.group(1)] = table
    summary = files['physical_summary.txt'].decode('utf-8')
    blocks = re.split(r'^=== ', summary, flags=re.M)[1:]
    bootstrap = []
    for block in blocks:
        period, days = re.match(r'(\w+): (\d+) days', block).groups()
        match = re.search(r'Stability, (\d+) week-block bootstraps over (\d+) weeks.*?: '
                          r'delay_out_per_day ([\d.]+) / (\d+) / ([\d.]+); '
                          r'upstream_pagerank ([\d.]+) / (\d+) / ([\d.]+)', block)
        reps, weeks, d_mean, d_max, d_top, p_mean, p_max, p_top = match.groups()
        for metric, mean, maximum, top in [('delay_out_per_day', d_mean, d_max, d_top),
                                           ('upstream_pagerank', p_mean, p_max, p_top)]:
            bootstrap.append(dict(period=period, days=int(days), metric=metric,
                replicates=int(reps), available_weeks=int(weeks), few_weeks=int(weeks)<8,
                mean_absolute_rank_change=float(mean), max_rank_change=int(maximum),
                top10_jaccard=float(top)))
    boot = pd.DataFrame(bootstrap)
    if set(tables) != set(boot.period):
        raise ValueError('Part 1 period summary does not match airport tables')
    boot.to_csv(out/'physical_bootstrap_summary.csv', index=False)
    pd.concat([table.assign(physical_period=period).reset_index()
               for period, table in tables.items()], ignore_index=True).to_csv(
                   out/'physical_airport_scores.csv', index=False)
    return tables


def physical_period_analysis(tables, out):
    volumes, contrasts, airport_rows, groups = [], [], [], []
    for period, table in tables.items():
        for metric in METRICS[1:]:
            values, _ = compare(table.departures_per_day, table[metric])
            volumes.append(dict(period=period, metric=metric, **values))
    for event, control in [('weather','normal')] + [(event, event+'_matched') for event in EVENTS]:
        a, b = tables[event], tables[control]
        cohort = a.index.intersection(b.index)
        a, b = a.loc[cohort], b.loc[cohort]
        for metric in METRICS:
            values, _ = compare(b[metric], a[metric])
            contrasts.append(dict(period=event, comparator=control, metric=metric,
                                  **values))
        pair = a[METRICS+['faa40']].join(b[METRICS], rsuffix='_control')
        for metric in ['departures_per_day','delay_out_per_day','delay_out_per_turnaround']:
            pair[metric+'_ratio'] = pair[metric]/pair[metric+'_control'].where(pair[metric+'_control']>0)
        for column in ['delay_out_per_day','volume_adjusted']:
            pair[column+'_rank'] = a[column].rank(ascending=False)
            pair[column+'_control_rank'] = b[column].rank(ascending=False)
        airport_rows.append(pair.assign(period=event, comparator=control).reset_index())
        for label, mask in [('all',pd.Series(True,index=cohort)),('faa40',a.faa40.eq(True)),
                            ('outside_faa40',a.faa40.eq(False))]:
            first, second = a.loc[mask], b.loc[mask]
            row = dict(period=event, comparator=control, group=label, n_airports=len(first))
            for key in ['departures_per_day','delay_out_per_day']:
                row[key] = first[key].sum()
                row[key+'_control'] = second[key].sum()
                row[key+'_ratio'] = row[key]/row[key+'_control'] if row[key+'_control'] else np.nan
            denom_a, denom_b = first.turnarounds_out_per_day.sum(), second.turnarounds_out_per_day.sum()
            if denom_a and denom_b and row['delay_out_per_day_control']:
                row['delay_per_turnaround_ratio'] = (row['delay_out_per_day']/denom_a)/(
                    row['delay_out_per_day_control']/denom_b)
            groups.append(row)
    pd.DataFrame(volumes).to_csv(out/'physical_volume_comparisons.csv',index=False)
    pd.DataFrame(contrasts).to_csv(out/'physical_period_rank_comparisons.csv',index=False)
    pd.concat(airport_rows,ignore_index=True).to_csv(out/'physical_event_airport_changes.csv',index=False)
    pd.DataFrame(groups).to_csv(out/'physical_event_group_changes.csv',index=False)


def cross_analysis(files, tables, overview, rankings, tests, adjusted, out):
    rotation, routes = {}, {}
    for period, _, _ in CROSS_PERIODS.values():
        r = csv(files,f'rotation_{period}_base_edges.csv')
        v = csv(files,f'route_{period}_base_edges.csv')
        rotation[period] = set(r.loc[r.weight.gt(0), ['source','target']].itertuples(index=False,name=None))
        routes[period] = set(v.loc[v.weight.gt(0) & v.day_share.ge(.5), ['source','target']].itertuples(index=False,name=None))
    rows, details, overlaps, directed = [], [], [], []
    for run in overview.itertuples(index=False):
        key = stem(run)
        period, alignment, dates = CROSS_PERIODS[run.period]
        if alignment == 'same_nominal_dates' and (run.start_utc, run.end_utc_inclusive) != ('2025-11-07','2025-11-17'):
            alignment = 'overlapping'
        common = rankings[key].index.intersection(tables[period].index)
        meta = dict(run=key, granger_period=run.period, granger_days=run.window_days,
                    lag=run.lag_hours, granger_start=run.start_utc,
                    granger_end_inclusive=run.end_utc_inclusive,
                    physical_period=period, physical_dates=dates, alignment=alignment)
        predictors = {'out_degree':rankings[key].loc[common,'out_degree']}
        volume_adjusted = adjusted.loc[adjusted.run.eq(key)].set_index('airport')
        if len(volume_adjusted):
            predictors['volume_adjusted_out_degree'] = volume_adjusted.volume_adjusted_score
        for metric_g, series in predictors.items():
            for metric_p in METRICS:
                result, pair = compare(series, tables[period].loc[common,metric_p])
                metadata = dict(**meta, granger_metric=metric_g, physical_metric=metric_p)
                rows.append(dict(**metadata, **result))
                if run.lag_hours == 1 and run.window_days == overview.loc[overview.period.eq(run.period),'window_days'].max():
                    details.append(pair.rename_axis('airport').reset_index().assign(**metadata))
        t = tests[key]
        t = t.loc[t.source.isin(common) & t.target.isin(common)
                  & np.isfinite(t.p_value) & np.isfinite(t.q_value)]
        available = set(zip(t.source,t.target))
        discovered = set(zip(t.loc[t.q_value.le(.05),'source'],t.loc[t.q_value.le(.05),'target']))
        for label, physical in [('positive_rotation',rotation[period]), ('regular_route',routes[period])]:
            physical = physical & available
            both, either = physical & discovered, physical | discovered
            overlaps.append(dict(**meta, edge_type=label, shared_airports=len(common),
                tested_pairs=len(available), granger_edges=len(discovered), physical_edges=len(physical),
                shared_edges=len(both), jaccard=len(both)/len(either) if either else np.nan,
                share_granger_on_physical=len(both)/len(discovered) if discovered else np.nan,
                physical_prevalence=len(physical)/len(available) if available else np.nan))
            for source,target in sorted(discovered):
                directed.append(dict(run=key, source=source, target=target, edge_type=label,
                                     physical_edge=(source,target) in physical))
    pd.DataFrame(rows).to_csv(out/'cross_network_rank_comparisons.csv',index=False)
    pd.concat(details,ignore_index=True).to_csv(out/'cross_network_reference_airports.csv',index=False)
    pd.DataFrame(overlaps).to_csv(out/'cross_network_edge_overlap.csv',index=False)
    pd.DataFrame(directed).to_csv(out/'granger_edge_physical_support.csv',index=False)


def make_cross_figures(out, overview):
    path = out/'figures'
    cross = pd.read_csv(out/'cross_network_rank_comparisons.csv')
    refs = overview.loc[overview.lag_hours.eq(1)].sort_values('window_days').drop_duplicates('period',keep='last')
    order = [stem(refs.loc[refs.period.eq(period)].iloc[0]) for period in CROSS_PERIODS]
    labels = ['March vs. normal', 'Newark (28 vs. 34 days)', 'FAA cuts (11 days)']
    chosen = ['departures_per_day','route_out_degree','route_betweenness','delay_out_per_day',
              'upstream_pagerank','volume_adjusted']
    display = ['Departures per day','Regular-route out-degree','Route betweenness',
               'Rotation delay per day','Upstream PageRank','Volume-adjusted rotation']
    m = cross[cross.granger_metric.eq('out_degree')].pivot(index='physical_metric',columns='run',values='spearman')
    m = m.reindex(index=chosen,columns=order)
    fig, ax = plt.subplots(figsize=(8.5,3.9),layout='constrained')
    im = ax.imshow(m.to_numpy(),vmin=-1,vmax=1,cmap='coolwarm',aspect='auto')
    ax.set_xticks(range(3),labels)
    ax.set_yticks(range(len(display)),display)
    for i in range(len(display)):
        for j in range(3):
            ax.text(j,i,f'{m.iloc[i,j]:.2f}',ha='center',va='center')
    fig.colorbar(im,ax=ax,label='Spearman rho',shrink=.8)
    ax.set_title('Granger out-degree versus physical-network scores')
    fig.savefig(path/'cross_network_rank_agreement.png',dpi=200)
    plt.close(fig)
    events = pd.read_csv(out/'physical_event_airport_changes.csv').set_index(['period','airport'])
    keys=[('newark_atc_outage','EWR'),('shutdown_flight_cuts','LGA'),
          ('shutdown_flight_cuts','JFK'),('shutdown_flight_cuts','DCA'),('shutdown_flight_cuts','EWR')]
    cases=events.loc[keys]
    fig, ax=plt.subplots(figsize=(8.5,3.7),layout='constrained')
    x=np.arange(len(cases))
    ax.bar(x-.18,cases.departures_per_day_ratio,.36,label='Departures per day',color='#345b80')
    ax.bar(x+.18,cases.delay_out_per_day_ratio,.36,label='Rotation delay per day',color='#bc653d')
    ax.axhline(1,color='#52616b',lw=.8,linestyle='--')
    ax.set_xticks(x,['Newark\nEWR','FAA cuts\nLGA','FAA cuts\nJFK','FAA cuts\nDCA','FAA cuts\nEWR'])
    ax.set_ylabel('Event / matched historical period')
    ax.legend(frameon=False)
    fig.savefig(path/'matched_event_airports.png',dpi=200)
    plt.close(fig)


def integrate(files,overview,rankings,tests,adjusted,out):
    physical = load_physical(files,out)
    physical_period_analysis(physical,out)
    cross_analysis(files,physical,overview,rankings,tests,adjusted,out)
    make_cross_figures(out,overview)
    (out/'source_physical_summary.txt').write_bytes(files['physical_summary.txt'])
    (out/'source_physical_propagation_curve.csv').write_bytes(files['physical_propagation_curve.csv'])
