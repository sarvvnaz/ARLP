"""Final entry point: shared workload/placement, four unchanged lock policies."""
import argparse
import csv
import json
from pathlib import Path

from allocation import allocate_taskset
from allocation.offload import offload_model_from_config
from config import Config
from generation import generate_taskset
from simulation import Simulator


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sets', type=int, default=100)
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--local-cores', type=int, default=8)
    parser.add_argument('--edge-servers', type=int, default=2)
    parser.add_argument('--edge-speed', type=float, default=2.0)
    parser.add_argument('--u-norm', type=float, default=0.5)
    parser.add_argument('--requests', type=int, default=80)
    parser.add_argument('--csp', type=float, default=0.1)
    parser.add_argument('--alpha', type=float, default=1.0)
    parser.add_argument('--gamma', type=float, default=0.25)
    parser.add_argument('--output', type=Path, default=Path('results/current'))
    args = parser.parse_args()
    if args.sets < 1 or args.alpha < 0:
        parser.error('sets must be positive and alpha nonnegative')
    args.output.mkdir(parents=True, exist_ok=True)
    if any((args.output / name).exists() for name in ('raw.csv', 'summary.csv', 'config.json')):
        parser.error('output already contains results; choose a new --output directory')
    settings = dict(num_cores=args.local_cores, num_edge_servers=args.edge_servers,
                    cores_per_edge_server=8, edge_speeds=(args.edge_speed,),
                    num_tasks=4, num_resources=4, heavy_only=False,
                    u_norm=args.u_norm, accesses_per_resource=args.requests,
                    csp=args.csp, offload_factor=args.gamma)
    rows = []
    for seed in range(args.seed, args.seed + args.sets):
        cfg = Config(seed=seed, **settings)
        taskset = generate_taskset(cfg)
        plan = allocate_taskset(taskset, offload=offload_model_from_config(cfg))
        for label, protocol in [('FIFO', 'fifo'), ('LPP', 'lpp'),
                                ('V1', 'adaptive'), ('ARLP', 'arlp')]:
            row = dict(seed=seed, protocol=label, allocation_feasible=int(plan.feasible),
                       simulated=0, schedulable=0, deadline_misses='',
                       decisions=0, spins=0, suspends=0, forced_demotions=0,
                       offloaded_tasks=sum(p.server_id is not None for p in plan.placements.values()))
            if plan.feasible:
                sim = Simulator(taskset, plan=plan, protocol=protocol,
                                suspension_alpha=args.alpha,
                                horizon=taskset.hyperperiod)
                result = sim.run()
                log = sim.adaptive_log
                row.update(simulated=1, schedulable=int(result.all_deadlines_met),
                           deadline_misses=len(result.deadline_misses), decisions=log.total,
                           spins=log.spins, suspends=log.suspends,
                           forced_demotions=log.forced_demotions)
            rows.append(row)
        print(f'seed {seed}: allocation={plan.feasible}', flush=True)
    summary = []
    for label in ('FIFO', 'LPP', 'V1', 'ARLP'):
        selected = [r for r in rows if r['protocol'] == label]
        runs = sum(r['simulated'] for r in selected)
        success = sum(r['schedulable'] for r in selected)
        summary.append(dict(protocol=label, generated=args.sets, simulated=runs,
                            allocation_feasibility_pct=100 * runs / args.sets,
                            overall_success_pct=100 * success / args.sets,
                            conditional_schedulability_pct=100 * success / runs if runs else ''))
    for name, records in [('raw.csv', rows), ('summary.csv', summary)]:
        with (args.output / name).open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    config = dict(settings=settings, alpha=args.alpha, seed=args.seed, sets=args.sets,
                  transfer_model='fixed pre-compute delay per job; original deadline',
                  release_model='synchronous periodic releases over one hyperperiod',
                  allocation='lock-free screening, not a blocking-aware proof')
    (args.output / 'config.json').write_text(json.dumps(config, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
