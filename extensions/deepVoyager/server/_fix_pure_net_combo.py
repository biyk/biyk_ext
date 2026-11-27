# Add conditional scorer term to pure_net._accumulate_v6_pair

path = r'C:\Users\b5\AppData\Local\FoundryVTT\Data\modules\biyk_ext\extensions\deepVoyager\server\arent\pure_net.py'

with open(path, 'r', encoding='utf-8') as f:
    lines = f.readlines()

# Find the line with "triples, top = [], float" in _accumulate_v6_pair (around line 372)
triples_line_idx = None
for i, line in enumerate(lines):
    if 'triples, top' in line and '_accumulate_v6_pair' not in lines[max(0,i-10):i]:
        # Check we're inside _accumulate_v6_pair by looking backwards for def
        for j in range(i-1, max(i-50, 0), -1):
            if 'def _accumulate_v6_pair' in lines[j]:
                triples_line_idx = i
                break
        break

if triples_line_idx is None:
    print("ERROR: could not find triples line")
else:
    # Find the scoring line (u = lp0["targets"].get(t))
    scoring_line_idx = None
    for i in range(triples_line_idx, min(triples_line_idx + 15, len(lines))):
        if 'lp0["targets"].get(t' in lines[i] and 'lp0["weapons"]' in lines[i]:
            scoring_line_idx = i
            break
    
    # Find the NLL line (logz - ...)
    nll_line_idx = None
    for i in range(scoring_line_idx or triples_line_idx, min(triples_line_idx + 30, len(lines))):
        if 'nll = logz' in lines[i] and 'lp0["targets"]' in lines[i]:
            nll_line_idx = i
            break
    
    # Build feature extraction code (insert before triples line)
    feat_extract_lines = [
        '        # Per-target path features from obs1 state for conditional scorer.\n',
        '        d_cfg = self.cfg.dims or {}\n',
        '        me_feat_len = int(d_cfg.get("me_feat", 30))\n',
        '        target_width = int(d_cfg.get("enemy_feat", 25))\n',
        '        n_targets = int(self.dims["targets"])\n',
        '        per_target_feats_s1 = []\n',
        '        st1 = s1.get("state", [])\n',
        '        for t_idx in range(n_targets):\n',
        '            start = me_feat_len + t_idx * target_width + 22\n',
        '            end = start + 3\n',
        '            if end <= len(st1):\n',
        '                per_target_feats_s1.append(st1[start:end])\n',
        '            else:\n',
        '                per_target_feats_s1.append([0.0, 0.0, 0.0])\n',
        '        # W_m from params: [n_modes, 3], init=zero.\n',
        '        lm_w = self.params.get("combo_lm_w", [[0.0]*3 for _ in range(M)])\n',
        '        n_modes_actual = len(lm_w)\n',
        '        # Compute lm[t,m] = sum_k W_m[m,k] * feat[t,k]\n',
        '        lm_table = []  # [T][M]\n',
        '        for t_idx in range(n_targets):\n',
        '            row = []\n',
        '            for m_idx in range(n_modes_actual):\n',
        '                val = sum(lm_w[m_idx][k] * per_target_feats_s1[t_idx][k]\n',
        '                          for k in range(3))\n',
        '                row.append(val)\n',
        '            lm_table.append(row)\n',
    ]
    
    # Replace scoring line to include lm_val
    new_scoring_line = lines[scoring_line_idx].rstrip('\r\n') + '\n' if scoring_line_idx else ''
    # Insert lm computation before the u assignment, then modify it
    
    result = (lines[:triples_line_idx] 
              + feat_extract_lines 
              + lines[triples_line_idx:scoring_line_idx])
    
    # Modify the scoring line to include lm_val
    if scoring_line_idx is not None:
        old_scoring = lines[scoring_line_idx].rstrip('\r\n')  # keep indent
        new_scoring = (old_scoring.replace(
            'u = lp0["targets"].get(t, PAD) + lp0["weapons"].get(a, PAD)',
            'lm_val = lm_table[t][m] if t < len(lm_table) and m < n_modes_actual else 0.0\n'
            '                    u = lp0["targets"].get(t, PAD) + lp0["weapons"].get(a, PAD) + lm_val'))
        result += [new_scoring + '\n']
    
    # Replace NLL line to include lm for the label triple
    if nll_line_idx is not None:
        old_nll = lines[nll_line_idx].rstrip('\r\n')  # keep indent
        new_nll = (old_nll.replace(
            'lp0["targets"].get(ti, PAD) + lp0["weapons"].get(ai, PAD)',
            'lp0["targets"].get(ti, PAD) + lp0["weapons"].get(ai, PAD)\n'
            '                            + lm_table[ti][mi] if ti < len(lm_table) and mi < n_modes_actual else 0.0'))
        result += [new_nll + '\n']
    
    # Add remaining lines after NLL line
    if nll_line_idx is not None:
        result += lines[nll_line_idx+1:]
    else:
        result += lines[triples_line_idx:]  # fallback
    
    with open(path, 'w', encoding='utf-8') as f:
        f.writelines(result)
    
    print(f"OK - added feat extraction at {triples_line_idx}, scoring at {scoring_line_idx}")
