# MBA — improvements codebase

This directory has both the paper reproduction AND our improvements layered
on top:

  Paper reproduction:
    bash MAB/train_multiple.sh         (multi-hop control, paper Table 3)
    bash MAB/train_single_control.sh   (single-hop control, paper Table 2)

  Improvements:
    bash MAB/train_unified.sh          (unified bandit, no improvements yet)
    bash MAB/train_entropy.sh          (unified + entropy regularization)

  Oracle ceiling analysis:
    python3 oracle_em.py [flan_t5_xl|flan_t5_xxl]
