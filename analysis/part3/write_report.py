"""Generate the English Part 3 report from the integrated result tables."""
import argparse
from pathlib import Path
import pandas as pd

GRANGER = ['baseline_mar2025', 'newark_atc_2025', 'faa_cuts_2025']
PHYSICAL = ['normal', 'newark_atc_outage', 'shutdown_flight_cuts']
LABELS = ['March / normal', 'Newark', 'FAA cuts']
WINDOWS = [28,28,11]
RUNS = [f'{p}_{d}d_lag1' for p,d in zip(GRANGER,WINDOWS)]


def table(headers, rows):
    return '\n'.join(['| '+' | '.join(headers)+' |', '| '+' | '.join(['---']*len(headers))+' |']
                     + ['| '+' | '.join(map(str,row))+' |' for row in rows])


def write_report(out):
    def read(name):
        return pd.read_csv(out/(name+'.csv'))
    cross=read('cross_network_rank_comparisons')
    edge=read('cross_network_edge_overlap')
    group=read('physical_event_group_changes').query("group == 'all'").set_index('period')
    airports=read('physical_event_airport_changes').set_index(['period','airport'])
    boot=read('physical_bootstrap_summary').query("metric == 'delay_out_per_day'").set_index('period')
    stability=read('source_sensitivity_stability')
    volume=read('traffic_rank_comparisons').set_index('run')
    paired=read('network_comparisons')
    ewr=read('source_airport_period_summary').query("airport == 'EWR'").set_index('period')
    ranks=read('all_rankings_and_testability')
    cross_primary=cross[cross.granger_metric.eq('out_degree') & cross.physical_metric.eq('delay_out_per_day')].set_index('run').loc[RUNS]
    cross_adjusted=cross[cross.granger_metric.eq('volume_adjusted_out_degree') & cross.physical_metric.eq('volume_adjusted')].set_index('run').loc[RUNS]
    rot_edge=edge[edge.edge_type.eq('positive_rotation')].set_index('run').loc[RUNS]
    sourcevol=read('physical_volume_comparisons').query("metric == 'delay_out_per_day'").set_index('period')
    physical_rows=[]
    edge_rows=[]
    for label,run,period in zip(LABELS,RUNS,PHYSICAL):
        r=cross_primary.loc[run]
        a=cross_adjusted.loc[run]
        e=rot_edge.loc[run]
        physical_rows.append([label,f'{r.spearman:.3f}',f'{int(r.top10_overlap)} ({int(r.top10_size_a)}/{int(r.top10_size_b)})',
                              f'{a.spearman:.3f}'])
        edge_rows.append([label,f'{int(e.shared_edges)}/{int(e.granger_edges)}',f'{100*e.share_granger_on_physical:.1f}%',
                          f'{100*e.physical_prevalence:.1f}%',f'{e.jaccard:.3f}'])
    events=['weather','crowdstrike_it_outage','newark_atc_outage','shutdown_other_days','shutdown_flight_cuts']
    event_labels=['Weather / normal','CrowdStrike','Newark','Other shutdown days','FAA cuts']
    event_rows=[[label,f'{r.departures_per_day_ratio:.2f}',f'{r.delay_out_per_day_ratio:.2f}',
                 f'{r.delay_per_turnaround_ratio:.2f}'] for label,r in zip(event_labels,[group.loc[p] for p in events])]
    sensitivities=[]
    for label,p,w,run in zip(['March','Newark','FAA cuts'],GRANGER,WINDOWS,RUNS):
        values=stability[stability.period.eq(p)].set_index(['window_days','lag_hours']).spearman_out_degree
        sensitivities.append([label,w,f'{values.loc[(7,1)]:.3f}',f'{values.loc[(w,2)]:.3f}',
                              f'{values.loc[(w,3)]:.3f}',f'{volume.loc[run,"spearman"]:.3f}'])
    ewr_rows=[]
    for label,p,w,run in zip(['March','Newark','FAA cuts'],GRANGER,WINDOWS,RUNS):
        r=ewr.loc[p]
        degree=ranks.loc[ranks.run.eq(run)&ranks.airport.eq('EWR'),'out_degree'].iloc[0]
        ewr_rows.append([label,w,f'{r.completed_per_day:.2f}',f'{r.weighted_mean_dep_delay_min:.2f}',
                         f'{100*r.cancel_rate:.2f}%',int(degree)])
    def period_rho(a,b,window):
        row=paired[paired.period_a.eq(a)&paired.period_b.eq(b)&paired.window_a.eq(window)&
                   paired.window_b.eq(window)&paired.lag_a.eq(1)&paired.lag_b.eq(1)].iloc[0]
        return row.spearman,int(row.ordered_top10_overlap)
    rho_newark,top_newark=period_rho(GRANGER[0],GRANGER[1],28)
    rho_faa,_=period_rho(GRANGER[0],GRANGER[2],7)
    lga=airports.loc[('shutdown_flight_cuts','LGA')]
    ewr_change=airports.loc[('newark_atc_outage','EWR')]
    faa=airports.loc['shutdown_flight_cuts']
    lga_test=ranks[ranks.run.eq(RUNS[-1])&ranks.airport.eq('LGA')].iloc[0]
    lines=[
        '# Airport Network Comparisons and Event Analysis','',
        'Part 3 integrates the route and aircraft-rotation networks from Part 1 with the 24 Granger networks from Part 2. The strongest contrast appears during the FAA cuts. LGA led the physical rotation ranking, while its outgoing Granger tests produced no significant edges. Airport importance depends on whether the question concerns operational volume, delay associated with aircraft rotations, or the ability of one airport’s delay history to predict another’s.','',
        '## Data and comparison methods','',
        'Part 1 constructs route and rotation scores on the full network and reports them for 61 candidate airports. A regular route operates on at least half the days in its period. A positive rotation edge links an inbound aircraft’s origin to the airport where the carrier attributed delay to that aircraft’s next departure. The primary physical score is outgoing rotation-linked delay minutes per day. Part 2 estimates predictive dependence from hourly delay residuals and applies a 5% Benjamini-Hochberg correction within each network. Its primary source score is significant outgoing Granger edge count. Both exports contain the same 61 candidate airport IDs.','',
        'We compare Spearman ranks on shared airports and retain all ties at the top-ten cutoff for the cross-network comparison. The volume-adjusted comparison uses the supplied Part 1 log-scale residual ranking and Part 3 residuals from regressing Granger out-degree on log completed flights per day. These are separate descriptive adjustments. Directed edge overlap is evaluated only on airport pairs with successful Granger tests. Rotation edges must have positive weight, and route edges must meet the regular-route criterion.','',
        table(['Comparison','Part 1 dates','Part 2 reference dates','Interpretation'],[
            ['March / normal','906 labeled normal days','Mar 1–28, 2025','Context only'],
            ['Newark','Apr 28–May 31, 2025','Apr 28–May 25, 2025','Overlapping windows'],
            ['FAA cuts','Nov 7–17, 2025','Nov 7–17, 2025','Same nominal dates']]),'',
        'The three Granger references use lag order 1. The FAA date labels agree across the exports. Part 2 boundaries are UTC, while the physical archive reports calendar dates without an hourly boundary convention. March is a baseline with unverified weather status.','',
        '## Where the network rankings agree','',
        table(['Comparison','Out-degree vs. rotation rho','Shared top airports (set sizes)','Adjusted rank rho'],physical_rows),'',
        f'Newark shows the strongest contextual agreement, with rho {cross_primary.loc[RUNS[1],"spearman"]:.3f}, although the physical window extends six days later. LGA ranks first by Granger out-degree and ninth by rotation delay. DFW ranks first by rotation delay. During the FAA cuts, LGA has {lga.delay_out_per_day:,.0f} rotation-linked minutes per day and zero significant outgoing Granger edges across {int(lga_test.tested_out)} successful outgoing tests. MEM and FLL tie at seven Granger out-edges, while MEM is 57th by rotation delay. The FAA adjusted rank correlation is close to zero.','',
        '![Granger out-degree and physical-network rankings](figures/cross_network_rank_agreement.png)','',
        table(['Comparison','Shared rotation / Granger edges','Granger edges with rotation','Rotation prevalence among tested pairs','Edge Jaccard'],edge_rows),'',
        'The FAA comparison finds 69 of 117 Granger edges on positive rotation links. Positive rotation links are already common among the tested pairs, and the low Jaccard value reflects the much larger physical edge set. These descriptive overlaps identify where the two measurements coincide. They do not establish an aircraft mechanism for a predictive link. Regular-route overlaps are available in the accompanying tables.','',
        '## Normal days and matched event comparisons','',
        f'On labeled normal days, rotation delay ranks correlate {sourcevol.loc["normal","spearman"]:.3f} with departures per day. The weather-day correlation is {sourcevol.loc["weather","spearman"]:.3f}. Across the 61 source airports, weather days have about twice the rotation-linked delay per day and slightly fewer departures per day. Part 1 compares each event with the corresponding calendar window in other years, using non-event days. The ratios below are calculated from summed daily scores across the 61 source airports. Delay per turnaround weights airports by their turnaround counts.','',
        table(['Physical comparison','Departures ratio','Rotation delay per day ratio','Delay per turnaround ratio'],event_rows),'',
        f'During the Newark window, EWR departures fall to {100*ewr_change.departures_per_day_ratio:.1f}% of their matched historical level and rotation-linked delay per turnaround rises to {ewr_change.delay_out_per_turnaround_ratio:.2f} times that level. The total across the 61 source airports falls slightly, so the EWR result is localized in this aggregate comparison. During FAA cuts, LGA has {lga.delay_out_per_day_ratio:.2f} times its matched rotation delay per day with {100*(1-lga.departures_per_day_ratio):.1f}% fewer departures. The corresponding delay ratios for JFK, DCA and EWR are {faa.loc["JFK","delay_out_per_day_ratio"]:.2f}, {faa.loc["DCA","delay_out_per_day_ratio"]:.2f} and {faa.loc["EWR","delay_out_per_day_ratio"]:.2f}.','',
        '![Selected airports relative to their matched historical windows](figures/matched_event_airports.png)','',
        '## Predictive ranking stability and operations','',
        table(['Period','Reference days','7 days lag 1 rho','Longest lag 2 rho','Longest lag 3 rho','Volume vs. degree rho'],sensitivities),'',
        'Each stability correlation uses that period’s longest-window lag-1 network as its reference. Seven-day rankings have low agreement with the longer references. At fixed longest windows, varying the lag produces greater agreement. Changing the window also changes the observations and detection power. The package includes comparisons restricted to directed pairs successfully tested in both Granger runs, so unavailable tests are not treated as observed non-edges.','',
        f'The same-length March and Newark 28-day lag-1 comparison has rho {rho_newark:.3f} and {top_newark} shared airport in the supplied ordered top ten. The seven-day March and FAA comparison has rho {rho_faa:.3f}. The 11-day FAA reference has no equal-length March network in Part 2. This is separate from the matched historical physical controls, which are included above.','',
        '![Granger ranking stability against the longest lag-1 reference](figures/ranking_sensitivity.png)','',
        table(['Part 2 period','Days','EWR flights per day','EWR departure delay min','EWR canceled','EWR out-degree'],ewr_rows),'',
        'EWR’s average departure delay increases from 8.13 minutes in March to 32.61 minutes in the Newark interval. Its cancellation rate reaches 9.99% in the FAA interval. These operational outcomes and Granger out-degree describe different aspects of the same airport.','',
        '## Uncertainty and interpretation','',
        f'Part 1’s 100-replicate calendar-week bootstrap reports mean top-ten Jaccard of {boot.loc["normal","top10_jaccard"]:.2f} on normal days over {int(boot.loc["normal","available_weeks"])} weeks and {boot.loc["weather","top10_jaccard"]:.2f} on weather days over {int(boot.loc["weather","available_weeks"])} weeks for rotation out-strength. The Newark and FAA event windows have only {int(boot.loc["newark_atc_outage","available_weeks"])} and {int(boot.loc["shutdown_flight_cuts","available_weeks"])} available weeks, so their bootstrap summaries are indicative. Granger window and lag sensitivity measures a different source of variation. The consensus table summarizes detections across settings, which use overlapping observations.','',
        'Physical normal/weather comparisons and matched event controls are available in Part 1. The Granger export contains neither weather-stratified models nor historical matched-event models. In both parts, differences can reflect scheduling, seasonal and annual changes, data availability and statistical power. The results support descriptive comparisons of observed operations and conditional predictions.','',
        '## Reproducibility','',
        'The analysis uses the supplied physical_network and results_granger archives. The two input summaries, run catalog, rank and edge tables, bootstrap summaries, and source hashes accompany the code. The optional hourly table reproduces the supplied operating summaries and extends the volume comparisons to every window.','']
    (out/'part3_report_en.md').write_text('\n'.join(lines).replace('’',"'"),encoding='utf-8')


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results',type=Path)
    write_report(parser.parse_args().results)
