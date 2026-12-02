"""Check every headline number in the paper against the committed result files.

Run from the repository root:  python scripts/check_paper_numbers.py
Nothing is re-computed by hand: each number is counted from a raw result file, and the script prints the paper's
figure next to the file's figure with PASS or FAIL. It runs in a few seconds, so a reader can confirm the reported
results without re-running the mutation study (which takes hours; see REPLICATION.md for that).
"""
import json
import os
import re
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
fails = 0


def p(*parts):
    return os.path.join(ROOT, *parts)


def check(claim, paper, actual, source):
    global fails
    ok = paper == actual
    fails += not ok
    print(f"{'PASS' if ok else 'FAIL'}  {claim}: paper {paper}, files {actual}   [{source}]")


def cosmic(path):
    """(mutants, killed, survived, other) from a cosmic-ray dump (one JSON [work_item, result] per line)."""
    n = k = s = o = 0
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            _, res = json.loads(line)
            out = (res or {}).get('test_outcome')
            n += 1; k += out == 'killed'; s += out == 'survived'; o += out not in ('killed', 'survived')
    return n, k, s, o


# 1. Hand-selected mutants, fairness gate (Section 4.3)
m = json.load(open(p('scripts', 'mutation_results.json')))['experiment_1_mutants']
check('hand-selected mutants on the fairness gate', 7, m['total_mutants'], 'scripts/mutation_results.json')
check('hand-selected mutants caught', 4, m['caught'], 'scripts/mutation_results.json')

# 2. Tool-generated mutants, fairness gate (Section 4.4): original run, text log
log = open(p('mutation_study', 'cosmic_ray_results.txt')).read()
outcomes = re.findall(r'test outcome: TestOutcome\.(\w+)', log)
check('tool-generated mutants on the fairness gate', 20, len(outcomes), 'mutation_study/cosmic_ray_results.txt')
check('tool-generated fairness mutants killed', 20, outcomes.count('KILLED'), 'mutation_study/cosmic_ray_results.txt')

# 3. Rule-generated sweep of the fairness test suite (Section 4.5)
s = json.load(open(p('scripts', 'systematic_test_adequacy_results.json')))
check('rule-generated candidates that apply', 23, s['applicable_candidates'], 'scripts/systematic_test_adequacy_results.json')
check('rule-generated candidates caught', 2, s['caught'], 'scripts/systematic_test_adequacy_results.json')

# 4. Same rules on all three gates (Section 4.8)
c = json.load(open(p('scripts', 'cross_gate_mutation_results_run1.json')))
rules = {r: [0, 0] for r in ('delete-test', 'vacuous-assertion', 'wrong-input')}
for gate in ('fairness', 'security', 'compliance'):
    for r, v in c[gate]['part_b_summary']['by_rule'].items():
        rules[r][0] += v['applicable']; rules[r][1] += v['caught']
removed = rules['delete-test'][0] + rules['vacuous-assertion'][0]
removed_caught = rules['delete-test'][1] + rules['vacuous-assertion'][1]
src = 'scripts/cross_gate_mutation_results_run1.json'
check('deleted tests + vacuous assertions, all three gates', 60, removed, src)
check('  of which caught', 0, removed_caught, src)
check('corrupted test inputs, all three gates', 9, rules['wrong-input'][0], src)
check('  of which caught', 6, rules['wrong-input'][1], src)

# 5. Tool-generated mutants on the two new gates, run 1 (Section 4.8)
sec = cosmic(p('mutation_study', 'cosmic_ray_dump_security.jsonl'))
com = cosmic(p('mutation_study', 'cosmic_ray_dump_compliance.jsonl'))
check('tool-generated mutants, security + compliance', 110, sec[0] + com[0], 'mutation_study/cosmic_ray_dump_{security,compliance}.jsonl')
check('  of which survived', 19, sec[2] + com[2], 'mutation_study/cosmic_ray_dump_{security,compliance}.jsonl')

# 6. Hand classification of the 19 survivors
md = open(p('mutation_study', 'cosmic_ray_run1_survivors.md'), encoding='utf-8').read()
tot = re.search(r'(\d+) are not real faults: (\d+) equivalent and (\d+) date-coincidental', md)
gaps = re.search(r'(\d+) are real gaps: (\d+) in the security gate and (\d+) in the compliance gate', md)
check('survivors that are not real faults', 6, int(tot.group(1)), 'mutation_study/cosmic_ray_run1_survivors.md')
check('  equivalent', 5, int(tot.group(2)), 'mutation_study/cosmic_ray_run1_survivors.md')
check('  date-coincidental', 1, int(tot.group(3)), 'mutation_study/cosmic_ray_run1_survivors.md')
check('survivors that are real test gaps', 13, int(gaps.group(1)), 'mutation_study/cosmic_ray_run1_survivors.md')

# 7. After the added tests (run 2): only the non-real survivors should remain
sec2 = cosmic(p('mutation_study', 'cosmic_ray_dump_security_run2.jsonl'))
com2 = cosmic(p('mutation_study', 'cosmic_ray_dump_compliance_run2.jsonl'))
check('run 2 survivors (after the added tests) = the 5 equivalent mutants', 5, sec2[2] + com2[2],
      'mutation_study/cosmic_ray_dump_{security,compliance}_run2.jsonl')

print()
print('ALL CHECKS PASSED' if not fails else f'{fails} CHECK(S) FAILED')
sys.exit(1 if fails else 0)
