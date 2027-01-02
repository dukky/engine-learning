"""sides.py GAMES.jsonl...: what each side did in a match of `tc_match.py`: positions evaluated a move, ms a move, moves a second, memory (MB), and how the games ended."""
import collections, json, statistics as st, sys
G = [json.loads(l) for f in sys.argv[1:] for l in open(f)]; print(len(G), "games; ends:", dict(collections.Counter(g["reason"] for g in G)))
for k in "ab":
    n, m = sum(g["nodes"][k] for g in G), sum(g["nodes"]["moves_" + k] for g in G); s = sum(g["use"][k]["s"] for g in G)
    print(f"{k.upper()}: searches ended early for want of memory {sum(g.get('early', {}).get(k, 0) for g in G) if 'early' in G[0] else 'not counted'}; {n / m:,.0f} positions a move, {1000 * s / m:.1f} ms a move, {n / max(s, 1e-9):,.0f} a second; memory median {st.median(g['use'][k]['mb'] for g in G):.0f}, most {max(g['use'][k]['mb'] for g in G):.0f} MB")
