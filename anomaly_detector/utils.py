"""SAM-ED scoring and attribution for BGPShield route changes."""

import json
import math
import pickle
from collections import Counter
from functools import lru_cache
from ipaddress import ip_network
from itertools import chain
from pathlib import Path

import numpy as np
import pandas as pd


def candidates(frame, key):
    historical, updated, combined = Counter(), Counter(), Counter()
    for first, second in frame[["diff_path_1", "diff_path_2"]].values:
        left, right = set(first.split()), set(second.split())
        historical.update(left - right)
        updated.update(right - left)
        combined.update(left ^ right)

    def supported(counts):
        return tuple(sorted(asn for asn, count in counts.items() if count / len(frame) > 0.95))

    before, after = supported(historical), supported(updated)
    if before or after:
        return "AS", (before, after)
    either = supported(combined)
    if either:
        return "AS", (either,)
    return "Prefix", key


def event_aggregate(events):
    groups = {}
    for key, frame in events.items():
        culprit = candidates(frame, key)
        groups.setdefault(culprit, []).append(frame)
    culprit_to_df = {}
    for culprit, frames in groups.items():
        frame = pd.concat(frames, ignore_index=True)
        frame["culprit"] = json.dumps(culprit[1])
        culprit_to_df[culprit] = frame
    return link_root_cause(culprit_to_df)


def link_root_cause(culprit_to_df):
    rcs = list(culprit_to_df.keys())
    dfs = list(culprit_to_df.values())

    def rc_to_set(rc):
        culprit_type, culprit_tuple = rc
        assert culprit_type in ["Prefix", "AS"]
        if culprit_type == "AS":
            culprit_set = set(chain(*culprit_tuple))
        else:  # must be "Prefix"
            culprit_set = {ip_network(p) for p in culprit_tuple}
        return culprit_type, culprit_set

    def rc_set_related(rc1, rc2):
        t1, set1 = rc1
        t2, set2 = rc2
        if t1 != t2:
            return False
        if t1 == "AS":
            return set1 & set2
        else:  # t1 and t2 must be "Prefix"
            return prefix_sets_related(set1, set2)

    pool = list(map(rc_to_set, rcs))
    group_id = [-1] * len(culprit_to_df)
    id_group = {}
    next_id = 0
    for i in range(len(culprit_to_df)):
        if group_id[i] == -1:
            group_id[i] = next_id
            next_id += 1
            id_group[group_id[i]] = [i]
        for j in range(i + 1, len(culprit_to_df)):
            if group_id[j] == group_id[i]:
                continue
            if rc_set_related(pool[i], pool[j]):
                if group_id[j] == -1:
                    group_id[j] = group_id[i]
                    id_group[group_id[i]].append(j)
                else:
                    to_be_merged = id_group.pop(group_id[j])
                    id_group[group_id[i]] += to_be_merged
                    for k in to_be_merged:
                        group_id[k] = group_id[i]
    group_id_set = set(group_id)
    group_id_remapping = dict(zip(group_id_set, range(len(group_id_set))))
    for idx, df in enumerate(dfs):
        df["group_id"] = group_id_remapping[group_id[idx]]
    return pd.concat(dfs, ignore_index=True)


def prefix_sets_related(first, second):
    """Link overlapping or adjacent equal-length prefixes."""
    for a in first:
        for b in second:
            if a.version != b.version:
                continue
            if a.overlaps(b):
                return True
            if a.prefixlen == b.prefixlen:
                shift = a.max_prefixlen - a.prefixlen
                if abs((int(a.network_address) >> shift) - (int(b.network_address) >> shift)) <= 1:
                    return True
    return False


def asn_members(value):
    """Return complete ASN strings for one ASN or one AS_SET token."""
    import re

    if isinstance(value, (int, np.integer)):
        value = str(value)
    if not isinstance(value, str):
        raise TypeError(f"Expected ASN or AS_SET, got {type(value).__name__}")
    token = value.strip()
    if token.startswith("{") and token.endswith("}"):
        members = [part.strip() for part in token[1:-1].split(",")]
    else:
        members = [token]
    if not members or any(re.fullmatch(r"[0-9]+", member) is None for member in members):
        raise ValueError(f"Invalid ASN / AS_SET token: {value!r}")
    # AS_SET is unordered. Stable numeric order also determines representative ties.
    return tuple(sorted(set(members), key=lambda member: (int(member), member)))


def as_path_tokens(path):
    """Accept an ASN, a path string or a sequence of ASN / AS_SET tokens."""
    import re

    if isinstance(path, (int, np.integer)):
        source = [str(path)]
    elif isinstance(path, str):
        # Keep a brace-delimited AS_SET together even when it contains spaces.
        source = re.findall(r"\{[^{}]*\}|[^\s{}]+|[{}]", path)
    else:
        try:
            source = list(path)
        except TypeError as error:
            raise ValueError("Expected an ASN, path string or path sequence") from error
    tokens = []
    for token in source:
        members = asn_members(token)
        tokens.append(members[0] if len(members) == 1 else "{" + ",".join(members) + "}")
    return tokens


def dtw_pair_trace(first, second, embedding_distance):
    """Minimum cumulative DTW and every selected local distance, including zero.

    Inputs are token sequences with consecutive prepends already collapsed.
    A trace row is (first_index, second_index, representative1,
    representative2, local_distance). Inaccessible boundaries never participate
    in a tie with a complete, infinite-cost path.
    """
    n, m = len(first), len(second)
    if not n or not m:
        return (0.0 if n == m else np.inf), ()
    costs = np.full((n + 1, m + 1), np.inf)
    costs[0, 0] = 0.0
    predecessors = {}
    local_pairs = {}
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            local, rep1, rep2 = embedding_distance(first[i - 1], second[j - 1])
            local = float(local)
            if math.isnan(local) or local == -np.inf or rep1 is None or rep2 is None:
                raise ValueError(f"Invalid embedding distance for {first[i - 1]!r}, {second[j - 1]!r}")
            candidates = [
                (a, b)
                for a, b in ((i - 1, j - 1), (i - 1, j), (i, j - 1))
                if (a == b == 0) or (a > 0 and b > 0)
            ]
            previous = min(candidates, key=lambda pair: costs[pair])
            costs[i, j] = costs[previous] + local
            predecessors[i, j] = previous
            local_pairs[i, j] = (i - 1, j - 1, rep1, rep2, local)
    trace = []
    position = n, m
    while position != (0, 0):
        trace.append(local_pairs[position])
        position = predecessors[position]
    trace.reverse()
    return float(costs[n, m]), tuple(trace)


def _distance_functions(single_asn_distance):
    """Build local max-member distances and exact max(min-DTW) representatives.

    Local AS_SET distance still compares every member pair. A representative
    path, however, fixes one member at each AS_SET position for the *whole*
    DTW. Among those paths we maximize their minimum cumulative DTW scores.
    A branch's local-max DTW is an upper bound, so pruning is exact, not greedy.
    """

    @lru_cache(maxsize=300000)
    def member_distance(a, b):
        distance = float(single_asn_distance(a, b))
        if math.isnan(distance) or distance == -np.inf:
            raise ValueError(f"Invalid numeric embedding distance for AS{a}, AS{b}")
        return distance

    @lru_cache(maxsize=100000)
    def token_distance(a, b):
        best = None
        for left in asn_members(a):
            for right in asn_members(b):
                distance = member_distance(left, right)
                if best is None or distance > best[0]:
                    best = distance, left, right
        return best

    def embedding_distance(a, b):
        def token(value):
            members = asn_members(value)
            return members[0] if len(members) == 1 else "{" + ",".join(members) + "}"

        return token_distance(token(a), token(b))

    # Representative search already parsed every domain into complete ASN
    # strings. Reuse precisely the same validated/cache-backed scalar distance
    # there instead of repeatedly parsing those singleton strings as AS_SETs.
    embedding_distance.member_distance = member_distance

    def collapse(tokens):
        return [token for index, token in enumerate(tokens) if not index or token != tokens[index - 1]]

    def original_positions(tokens):
        result, clean, previous = [], [], None
        for token in tokens:
            if token != previous:
                clean.append(token)
            result.append(len(clean) - 1)
            previous = token
        return clean, result

    @lru_cache(maxsize=20000)
    def calculate(first, second):
        clean1, positions1 = original_positions(first)
        clean2, positions2 = original_positions(second)
        if not clean1 or not clean2:
            return (
                (0.0 if not clean1 and not clean2 else np.inf),
                " ".join(first),
                " ".join(second),
                0,
                (),
            )
        domains = [asn_members(token) for token in clean1 + clean2]
        n = len(clean1)
        variables = [index for index, members in enumerate(domains) if len(members) > 1]
        best = None

        def evaluate():
            fixed = [members[0] for members in domains]
            first_fixed, second_fixed = fixed[:n], fixed[n:]
            # Exactly the same prepend rule as evaluating these concrete paths.
            score, trace = dtw_pair_trace(
                collapse(first_fixed), collapse(second_fixed), embedding_distance
            )
            return (
                score,
                " ".join(first_fixed[index] for index in positions1),
                " ".join(second_fixed[index] for index in positions2),
                len(trace),
                trace,
            )

        # A concrete candidate establishes a lower bound before exact search.
        best = evaluate()
        if not variables or best[0] == np.inf:
            return best

        def search(depth):
            nonlocal best
            if depth == len(variables):
                candidate = evaluate()
                if candidate[0] > best[0]:
                    best = candidate
                return
            tokens = [
                members[0] if len(members) == 1 else "{" + ",".join(members) + "}"
                for members in domains
            ]
            upper, _ = dtw_pair_trace(tokens[:n], tokens[n:], embedding_distance)
            if upper <= best[0]:
                return
            index = variables[depth]
            members = domains[index]
            try:
                for member in members:
                    domains[index] = (member,)
                    search(depth + 1)
                    if best[0] == np.inf:
                        return
            finally:
                domains[index] = members

        search(0)
        return best

    def dtw_distance(first, second):
        result = calculate(tuple(as_path_tokens(first)), tuple(as_path_tokens(second)))
        return result[:4]

    def alignment(first, second):
        return calculate(tuple(as_path_tokens(first)), tuple(as_path_tokens(second)))[4]

    # Public trace contains precisely the pairs accumulated for the returned
    # concrete representative paths. Its length equals aligned_count.
    dtw_distance.alignment = alignment

    return embedding_distance, dtw_distance


def load_dtw(embedding_dir):
    """RouteViews loader with complete-ASN lookup and fixed representatives.

    Embeddings use decimal ASN strings as keys.
    """
    path = Path(embedding_dir) / "ases_knowledge_info_base_embd.emb"
    with path.open("rb") as stream:
        stored = pickle.load(stream)
    vectors = {}
    dimension = None
    if not stored:
        raise ValueError(f"Empty embedding file: {path}")
    for asn, value in stored.items():
        # The actual producer uses decimal string keys. Reject a conflicting
        # file format explicitly rather than silently reporting missing ASNs.
        if not isinstance(asn, str) or asn_members(asn) != (asn,):
            raise ValueError(f"Unexpected embedding ASN key in {path}: {asn!r}")
        vector = np.asarray(value, dtype=np.float32)
        if vector.ndim != 1 or not vector.size or not np.isfinite(vector).all():
            raise ValueError(f"Invalid embedding vector for AS{asn} in {path}")
        if dimension is None:
            dimension = vector.size
        if vector.size != dimension:
            raise ValueError(f"Inconsistent embedding dimensions for AS{asn} in {path}")
        vectors[asn] = vector

    def distance(a, b):
        if a == b:
            return 0.0
        if a not in vectors or b not in vectors:
            return np.inf
        value = float(np.linalg.norm(vectors[a] - vectors[b]))
        if not math.isfinite(value):
            raise ValueError(f"Nonfinite computed distance for existing AS{a}, AS{b}")
        return value

    embedding_distance, baseline_dtw = _distance_functions(distance)
    return _representative_search(embedding_distance, baseline_dtw)


def _representative_dtw_score(cost, selected, codes, n, collapse):
    """Score only: no string parsing or trace allocation inside the search."""
    left = np.empty(n, np.int64)
    right = np.empty(len(selected) - n, np.int64)
    nl = nr = 0
    for i in range(n):
        if not collapse or i == 0 or codes[selected[i]] != codes[selected[i - 1]]:
            left[nl] = selected[i]
            nl += 1
    for j in range(n, len(selected)):
        if not collapse or j == n or codes[selected[j]] != codes[selected[j - 1]]:
            right[nr] = selected[j]
            nr += 1
    dp = np.full(nr + 1, np.inf)
    dp[0] = 0.0
    for i in range(nl):
        previous = dp[0]
        dp[0] = np.inf
        for j in range(nr):
            old = dp[j + 1]
            dp[j + 1] = cost[left[i], right[j]] + min(previous, old, dp[j])
            previous = old
    return dp[nr]


def _representative_forest_bound(cost, domains, sizes, assigned, priorities, n):
    """Max-sum on one fixed DTW alignment gives a consistent-representative UB.

    Every horizontal/vertical alignment step introduces one new position, and
    every diagonal step introduces two. Its bipartite position graph is a
    forest, so exact tree messages avoid the Cartesian product of all domains.
    This upper bound requires nonnegative distances when concrete prepends are
    collapsed.
    """
    total = len(sizes)
    m = total - n
    width = domains.shape[1]
    active = domains.copy()
    counts = sizes.copy()
    active_priorities = priorities.copy()
    for i in range(total):
        if assigned[i] >= 0:
            active[i, 0] = assigned[i]
            for slot in range(sizes[i]):
                if domains[i, slot] == assigned[i]:
                    active_priorities[i, 0] = priorities[i, slot]
                    break
            counts[i] = 1
    dp = np.full((n + 1, m + 1), np.inf)
    dp[0, 0] = 0.0
    previous = np.zeros((n + 1, m + 1), np.int64)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            value = -np.inf
            for a in range(counts[i - 1]):
                for b in range(counts[n + j - 1]):
                    value = max(value, cost[active[i - 1, a], active[n + j - 1, b]])
            best = dp[i - 1, j - 1] if (i == j == 1 or i > 1 and j > 1) else np.inf
            direction = 0
            if i > 1 and (j == 1 or dp[i - 1, j] < best):
                best, direction = dp[i - 1, j], 1
            if j > 1 and (i == 1 or dp[i, j - 1] < best):
                best, direction = dp[i, j - 1], 2
            dp[i, j] = best + value
            previous[i, j] = direction
    graph = np.zeros((total, total), np.bool_)
    i, j = n, m
    while i > 0 and j > 0:
        graph[i - 1, n + j - 1] = True
        graph[n + j - 1, i - 1] = True
        direction = previous[i, j]
        if direction == 0:
            i, j = i - 1, j - 1
        elif direction == 1:
            i -= 1
        else:
            j -= 1
    parent = np.full(total, -2, np.int64)
    order = np.empty(total, np.int64)
    length = 0
    for root in range(total):
        if parent[root] != -2:
            continue
        parent[root] = -1
        order[length] = root
        length += 1
        pos = length - 1
        while pos < length:
            u = order[pos]
            pos += 1
            for v in range(total):
                if graph[u, v] and parent[v] == -2:
                    parent[v] = u
                    order[length] = v
                    length += 1
    values = np.zeros((total, width))
    messages = np.zeros((total, width))
    penalties = active_priorities.copy()
    choices = np.zeros((total, width), np.int64)
    for oi in range(total - 1, -1, -1):
        u = order[oi]
        for v in range(total):
            if parent[v] != u:
                continue
            for a in range(counts[u]):
                best, pick, best_penalty = -np.inf, 0, np.int64(9223372036854775807)
                for b in range(counts[v]):
                    edge = (
                        cost[active[u, a], active[v, b]] if u < n else cost[active[v, b], active[u, a]]
                    )
                    candidate = values[v, b] + edge
                    if candidate > best or candidate == best and penalties[v, b] < best_penalty:
                        best, pick, best_penalty = candidate, b, penalties[v, b]
                values[u, a] += best
                messages[v, a] = best
                penalties[u, a] += best_penalty
                choices[v, a] = pick
    bound = 0.0
    selected = np.empty(total, np.int64)
    selected_slot = np.zeros(total, np.int64)
    for oi in range(total):
        u = order[oi]
        if parent[u] < 0:
            best, pick, best_penalty = -np.inf, 0, np.int64(9223372036854775807)
            for a in range(counts[u]):
                if values[u, a] > best or values[u, a] == best and penalties[u, a] < best_penalty:
                    best, pick, best_penalty = values[u, a], a, penalties[u, a]
            bound += best
            selected_slot[u] = pick
        else:
            selected_slot[u] = choices[u, selected_slot[parent[u]]]
        selected[u] = active[u, selected_slot[u]]
    # Keep the upward messages: if this bound cannot close the branch, a
    # downward pass bounds every remaining member without a new forest solve.
    return bound, selected, (active, counts, parent, order, values, messages)


def _representative_member_bounds(cost, state, n):
    """All max-marginals of one alignment forest, with no inf subtraction.

    The value at [i, a] maximizes this fixed alignment's sum with member a at
    position i. It upper-bounds every concrete minimum-DTW in that subdomain.
    Domains may occur on either path, at any number of positions.
    """
    active, counts, parent, order, values, messages = state
    total, width = active.shape
    outside = np.zeros((total, width))
    root_values = np.zeros(total)
    children = np.empty(total, np.int64)
    prefix = np.zeros((total + 1, width))
    suffix = np.zeros((total + 1, width))
    for u in range(total):
        if parent[u] < 0:
            root_values[u] = np.max(values[u, : counts[u]])
    for oi in range(total):
        u = order[oi]
        if parent[u] < 0:
            other = 0.0
            for root in range(total):
                if parent[root] < 0 and root != u:
                    other += root_values[root]
            outside[u, : counts[u]] = other
        child_count = 0
        for v in range(total):
            if parent[v] == u:
                children[child_count] = v
                child_count += 1
        # Share sibling sums in both directions. Every message is visited a
        # constant number of times, including a star-shaped alignment forest.
        prefix[0, : counts[u]] = 0.0
        suffix[child_count, : counts[u]] = 0.0
        for ci in range(child_count):
            for a in range(counts[u]):
                prefix[ci + 1, a] = prefix[ci, a] + messages[children[ci], a]
        for ci in range(child_count - 1, -1, -1):
            for a in range(counts[u]):
                suffix[ci, a] = suffix[ci + 1, a] + messages[children[ci], a]
        for ci in range(child_count):
            v = children[ci]
            for b in range(counts[v]):
                best = -np.inf
                for a in range(counts[u]):
                    # Do not subtract one message from a total: inf-inf and
                    # floating cancellation would invalidate an upper bound.
                    rest = outside[u, a] + prefix[ci, a] + suffix[ci + 1, a]
                    edge = (
                        cost[active[u, a], active[v, b]] if u < n else cost[active[v, b], active[u, a]]
                    )
                    best = max(best, rest + edge)
                outside[v, b] = best
    return values + outside


def _representative_single_position(cost, path, opposite, index, choices):
    """One remaining variable anywhere: shared prefix/suffix, O(nm + km).

    Cost rows belong to path, columns to opposite; callers transpose when the
    variable is on the right. Both complete paths are retained. Only repeated
    consecutive concrete ASNs collapse. The caller certifies exact summation
    before using the differently grouped prefix/suffix arithmetic.
    """
    left = np.empty(len(path), np.int64)
    right = np.empty(len(opposite), np.int64)
    length = other_length = 0
    variable = -1
    for i in range(len(path)):
        value = -1 if i == index else path[i]
        if length == 0 or value != left[length - 1]:
            left[length] = value
            if i == index:
                variable = length
            length += 1
    for value in opposite:
        if other_length == 0 or value != right[other_length - 1]:
            right[other_length] = value
            other_length += 1

    prefix = np.full(other_length + 1, np.inf)
    suffix = np.full(other_length + 1, np.inf)
    prefix[0] = suffix[0] = 0.0
    for i in range(variable):
        previous = prefix[0]
        prefix[0] = np.inf
        for j in range(other_length):
            old = prefix[j + 1]
            prefix[j + 1] = cost[left[i], right[j]] + min(previous, old, prefix[j])
            previous = old
    for i in range(length - 1, variable, -1):
        previous = suffix[0]
        suffix[0] = np.inf
        for j in range(other_length):
            old = suffix[j + 1]
            suffix[j + 1] = cost[left[i], right[other_length - 1 - j]] + min(previous, old, suffix[j])
            previous = old

    entry = np.full(other_length, np.inf)
    exit_cost = np.full(other_length, np.inf)
    if variable == 0:
        entry[0] = 0.0
    else:
        for j in range(other_length):
            entry[j] = min(prefix[j], prefix[j + 1])
    if variable == length - 1:
        exit_cost[other_length - 1] = 0.0
    else:
        for j in range(other_length):
            exit_cost[j] = min(suffix[other_length - j], suffix[other_length - j - 1])

    best = -np.inf
    selected = choices[0]
    collapsed_score = 0.0
    have_collapsed_score = False
    for value in choices:
        joins_neighbor = (variable > 0 and value == left[variable - 1]) or (
            variable + 1 < length and value == left[variable + 1]
        )
        if joins_neighbor:
            if not have_collapsed_score:
                dp = np.full(other_length + 1, np.inf)
                dp[0] = 0.0
                last = -1
                for i in range(length):
                    if i == variable or left[i] == last:
                        continue
                    last = left[i]
                    previous = dp[0]
                    dp[0] = np.inf
                    for j in range(other_length):
                        old = dp[j + 1]
                        dp[j + 1] = cost[left[i], right[j]] + min(previous, old, dp[j])
                        previous = old
                collapsed_score = dp[other_length]
                have_collapsed_score = True
            value_score = collapsed_score
        else:
            row = np.inf
            value_score = np.inf
            for j in range(other_length):
                row = cost[value, right[j]] + min(entry[j], row)
                value_score = min(value_score, row + exit_cost[j])
        if value_score > best:
            best, selected = value_score, value
    return best, selected


@lru_cache(maxsize=1)
def _representative_extra_kernels():
    """Warm optional numerical kernels before metric workers fork."""
    try:
        from numba import njit
    except ImportError:
        return _representative_member_bounds, _representative_single_position
    marginal = njit(cache=True)(_representative_member_bounds)
    single = njit(cache=True)(_representative_single_position)
    cost = np.array([[0.0, 1.0], [1.0, 0.0]])
    active = np.array([[0, 1], [1, 0]], dtype=np.int64)
    state = (
        active,
        np.array([2, 1], dtype=np.int64),
        np.array([-1, 0], dtype=np.int64),
        np.arange(2, dtype=np.int64),
        np.array([[1.0, 0.0], [0.0, 0.0]]),
        np.zeros((2, 2)),
    )
    marginal(cost, state, 1)
    path = np.array([0, 1], dtype=np.int64)
    single(cost, path, path, 0, path)
    single(cost.T, path, path, 0, path)
    return marginal, single


@lru_cache(maxsize=1)
def _representative_search_kernels():
    """Compile once in the loader's parent process; Python remains a fallback."""
    try:
        from numba import njit
    except ImportError:
        return _representative_dtw_score, _representative_forest_bound
    score = njit(cache=True)(_representative_dtw_score)
    bound = njit(cache=True)(_representative_forest_bound)
    # Warm both signatures before metric workers fork, not once per candidate.
    cost = np.array([[0.0, 1.0], [1.0, 0.0]])
    domains = np.array([[0, 1], [1, 0]], dtype=np.int64)
    sizes = np.array([2, 1], dtype=np.int64)
    assigned = np.array([-1, 1], dtype=np.int64)
    score(cost, np.array([0, 1], dtype=np.int64), np.arange(2, dtype=np.int64), 1, True)
    bound(cost, domains, sizes, assigned, np.array([[0, 1], [0, 0]], dtype=np.int64), 1)
    return score, bound


def _representative_sums_exact(values, terms):
    """Prove that all nonnegative sums of <= terms costs are exact float64.

    Float32 Euclidean costs usually satisfy this. Other inputs retain a
    conservative rounding margin and never use equality to prune branches.
    """
    finite = values[np.isfinite(values)]
    if not finite.size or not math.isfinite(float(finite.max()) * terms):
        return not finite.size
    ratios = [float(value).as_integer_ratio() for value in finite]
    exponent = max(denominator.bit_length() - 1 for _, denominator in ratios)
    largest = max(
        numerator << (exponent - (denominator.bit_length() - 1)) for numerator, denominator in ratios
    )
    return largest * terms <= 2**53


def _representative_search(embedding_distance, baseline_dtw):
    """Exact fixed-representative max(min-DTW), accelerated without approximation."""
    score_kernel, bound_kernel = _representative_search_kernels()
    member_kernel, single_kernel = _representative_extra_kernels()
    member_distance = getattr(embedding_distance, "member_distance", None)
    if member_distance is None:
        member_distance = lambda a, b: embedding_distance(a, b)[0]

    @lru_cache(maxsize=20000)
    def calculate(first, second):
        original = first, second
        clean, positions = [], []
        for path in original:
            tokens, mapping = [], []
            for token in path:
                if not tokens or token != tokens[-1]:
                    tokens.append(token)
                mapping.append(len(tokens) - 1)
            clean.append(tokens)
            positions.append(mapping)
        n = len(clean[0])
        members = [asn_members(token) for path in clean for token in path]
        variables = [i for i, domain in enumerate(members) if len(domain) > 1]
        if not all(clean) or not variables:
            result = baseline_dtw(first, second)
            return (*result, baseline_dtw.alignment(first, second))
        combinations = math.prod(len(members[i]) for i in variables)
        if combinations <= 4 and len(variables) > 1:
            # Keep the measured small-domain fallback for multiple variables.
            # A single variable now has its own shared-prefix/suffix kernel.
            result = baseline_dtw(first, second)
            return (
                *result,
                baseline_dtw.alignment(first, second),
                {"evaluations": None, "tree_bounds": 0, "strategy": "baseline_small_domain"},
            )
        names = list(dict.fromkeys(asn for domain in members for asn in domain))
        ids = {asn: i for i, asn in enumerate(names)}
        domains = np.zeros((len(members), max(map(len, members))), dtype=np.int64)
        sizes = np.array([len(domain) for domain in members], dtype=np.int64)
        for i, domain in enumerate(members):
            domains[i, : len(domain)] = [ids[asn] for asn in domain]
        cost = np.zeros((len(names), len(names)))
        codes = np.arange(len(names), dtype=np.int64)
        selected = domains[:, 0].copy()
        # Test the canonical first candidate before expanding any AS_SET's
        # distance table. A genuine inf is already the maximum and its tie is
        # canonical; common missing-ASN cases need no representative search.
        for a in {domain[0] for domain in members[:n]}:
            for b in {domain[0] for domain in members[n:]}:
                cost[ids[a], ids[b]] = member_distance(a, b)
        initial_score = float(score_kernel(cost, selected, codes, n, True))

        def finish(candidate, score):
            concrete = [names[int(value)] for value in candidate]
            first_path = " ".join(concrete[i] for i in positions[0])
            second_path = " ".join(concrete[n + i] for i in positions[1])
            # Restore only the winner with the unchanged complete DTW trace.
            result = baseline_dtw(first_path, second_path)
            if result[0] != score:
                raise ArithmeticError("Representative search and final DTW scores disagree")
            return (*result, baseline_dtw.alignment(first_path, second_path))

        if math.isinf(initial_score):
            return finish(selected, initial_score)
        left = {asn for domain in members[:n] for asn in domain}
        right = {asn for domain in members[n:] for asn in domain}
        for a in left:
            for b in right:
                cost[ids[a], ids[b]] = member_distance(a, b)
        exact_sums = _representative_sums_exact(cost, len(members) - 1)
        if len(variables) == 1 and exact_sums:
            index = variables[0]
            choices = domains[index, : sizes[index]]
            if index < n:
                value, choice = single_kernel(cost, selected[:n], selected[n:], index, choices)
            else:
                value, choice = single_kernel(cost.T, selected[n:], selected[:n], index - n, choices)
            selected[index] = choice
            return finish(selected, value)
        ranks = [{ids[asn]: rank for rank, asn in enumerate(domain)} for domain in members]
        # Mixed-radix priority gives tree messages the same canonical tie rule
        # as ascending representative enumeration, without enumerating ties.
        weights = [1] * len(members)
        product = 1
        for i in range(len(members) - 1, -1, -1):
            weights[i] = product
            product *= int(sizes[i])
        # With inf, an infinite subtree can mask another subtree's finite
        # objective; ordinary max-sum ties then need not be globally canonical.
        # Nonexact sums can similarly mask a smaller contribution by rounding.
        canonical_bound = product <= np.iinfo(np.int64).max and exact_sums and np.isfinite(cost).all()
        priorities = np.zeros_like(domains)
        if canonical_bound:
            for i, size in enumerate(sizes):
                priorities[i, :size] = [rank * weights[i] for rank in range(size)]

        def signature(candidate):
            return tuple(ranks[i][int(value)] for i, value in enumerate(candidate))

        best = initial_score
        best_selected = selected.copy()
        best_signature = signature(best_selected)
        scores = {tuple(selected): initial_score}

        def improve(candidate, known_score=None):
            nonlocal best, best_selected, best_signature
            key = tuple(candidate)
            if known_score is not None:
                value = float(known_score)
                if len(scores) < 4096:
                    scores[key] = value
            elif key in scores:
                value = scores[key]
            else:
                value = float(score_kernel(cost, candidate, codes, n, True))
                if len(scores) < 4096:
                    scores[key] = value
            candidate_signature = signature(candidate)
            if value > best or value == best and candidate_signature < best_signature:
                best, best_selected, best_signature = value, candidate.copy(), candidate_signature

        def prunable(upper, branch_signature, candidate=None):
            if math.isinf(best):
                return (
                    branch_signature >= best_signature
                    or candidate is not None
                    and canonical_bound
                    and signature(candidate) >= best_signature
                )
            if exact_sums:
                return (
                    upper < best
                    or upper == best
                    and (
                        branch_signature >= best_signature
                        or candidate is not None
                        and canonical_bound
                        and signature(candidate) >= best_signature
                    )
                )
            if not math.isfinite(upper):
                return False
            # Both the tree sum and a DTW chain contain at most n+m-1
            # nonnegative costs. This exceeds the two standard gamma_k error
            # factors; strict comparison avoids a rounding-based equality claim.
            factor = np.finfo(float).eps * (len(members) * 8 + 8)
            if factor >= 0.5:
                return False
            conservative_upper = math.nextafter(upper / (1.0 - factor), math.inf)
            return conservative_upper < best

        def search(active, counts, active_priorities):
            while True:
                first_candidate = active[:, 0].copy()
                branch_signature = signature(first_candidate)
                if math.isinf(best) and branch_signature >= best_signature:
                    return
                unresolved = np.flatnonzero(counts > 1)
                if not len(unresolved):
                    improve(first_candidate)
                    return
                if len(unresolved) == 1 and exact_sums:
                    index = int(unresolved[0])
                    choices = active[index, : counts[index]]
                    if index < n:
                        value, choice = single_kernel(
                            cost, first_candidate[:n], first_candidate[n:], index, choices
                        )
                    else:
                        value, choice = single_kernel(
                            cost.T, first_candidate[n:], first_candidate[:n], index - n, choices
                        )
                    first_candidate[index] = choice
                    improve(first_candidate, known_score=value)
                    return

                assigned = np.where(counts == 1, first_candidate, -1)
                upper, candidate, state = bound_kernel(
                    cost, active, counts, assigned, active_priorities, n
                )
                improve(candidate)  # A forest witness still needs its actual minimum-DTW.
                if prunable(float(upper), branch_signature, candidate):
                    return

                # One downward pass bounds every member, rather than solving
                # a separate alignment forest for each possible assignment.
                marginal = member_kernel(cost, state, n)
                reduced, reduced_counts, reduced_priorities = (
                    active.copy(),
                    counts.copy(),
                    active_priorities.copy(),
                )
                removed = 0
                for index in unresolved:
                    keep = []
                    for slot in range(counts[index]):
                        earliest = list(branch_signature)
                        earliest[index] = ranks[index][int(active[index, slot])]
                        if not prunable(float(marginal[index, slot]), tuple(earliest)):
                            keep.append(slot)
                    removed += int(counts[index]) - len(keep)
                    if not keep:
                        return
                    reduced_counts[index] = len(keep)
                    reduced[index, : len(keep)] = active[index, keep]
                    reduced_priorities[index, : len(keep)] = active_priorities[index, keep]
                if removed:
                    active, counts, active_priorities = reduced, reduced_counts, reduced_priorities
                    continue  # A smaller domain can tighten the next alignment bound.
                break

            # Choose a small surviving domain first. Larger domains can then
            # be solved as the final shared-prefix/suffix variable. Canonical
            # ranks remain those of the original domains, regardless of order.
            index = min(unresolved, key=lambda i: (counts[i], i))
            for slot in range(counts[index]):
                child, child_counts, child_priorities = (
                    active.copy(),
                    counts.copy(),
                    active_priorities.copy(),
                )
                child[index, 0] = active[index, slot]
                child_counts[index] = 1
                child_priorities[index, 0] = active_priorities[index, slot]
                search(child, child_counts, child_priorities)

        search(domains, sizes, priorities)
        return finish(best_selected, best)

    def no_sets(path):
        if isinstance(path, str):
            return "{" not in path
        if isinstance(path, (int, np.integer)):
            return True
        if isinstance(path, (list, tuple)):
            return not any(isinstance(token, str) and "{" in token for token in path)
        return False  # Other iterables are parsed once below, without consuming them here.

    def dtw_distance(first, second):
        if no_sets(first) and no_sets(second):
            return baseline_dtw(first, second)
        return calculate(tuple(as_path_tokens(first)), tuple(as_path_tokens(second)))[:4]

    def alignment(first, second):
        if no_sets(first) and no_sets(second):
            return baseline_dtw.alignment(first, second)
        return calculate(tuple(as_path_tokens(first)), tuple(as_path_tokens(second)))[4]

    dtw_distance.alignment = alignment
    return dtw_distance
