from .sbc_dehaze import SBCDehaze

def build_model(cfg):
    m = cfg['MODEL']
    return SBCDehaze(
        in_chans=3,
        embed_dims=m.get('EMBED_DIMS', [24, 48, 96, 48, 24]),
        depths=m.get('DEPTHS', [8, 8, 16, 8, 8]),
        num_iters=m.get('CURVE_ITERS', 8),
        input_range=m.get('INPUT_RANGE', 'minus_one_one'),
        gamma_limit_t=m.get('T_GAMMA_LIMIT', 0.14),
        gamma_limit_r=m.get('R_GAMMA_LIMIT', 0.18),
        curve_eps=m.get('CURVE_EPS', 1e-6),
        state_eps=m.get('STATE_EPS', 1e-3),
        clamp_each_step=m.get('CURVE_CLAMP_EACH_STEP', False),
        t_bias_init=m.get('T_BIAS_INIT', 0.01),
        r_bias_init=m.get('R_BIAS_INIT', 0.03),
        curve_stage_t_init=m.get('CURVE_STAGE_T_INIT', (0.07, 0.06, 0.055, 0.05, 0.045, 0.04, 0.035, 0.03)),
        curve_stage_r_init=m.get('CURVE_STAGE_R_INIT', (0.04, 0.038, 0.035, 0.032, 0.03, 0.028, 0.026, 0.024)),
        t_only_positive=m.get('T_ONLY_POSITIVE', False),
        r_signed=m.get('R_SIGNED', True),
        final_clamp_only=m.get('FINAL_CLAMP_ONLY', True),
        use_refine_head=m.get('USE_REFINE_HEAD', True),
        refine_scale=m.get('REFINE_SCALE', 0.10),
        use_detail_branch=m.get('USE_DETAIL_BRANCH', True),
        detail_scale=m.get('DETAIL_SCALE', 0.20),
        detail_gate_init_bias=m.get('DETAIL_GATE_INIT_BIAS', -1.25),
    )
