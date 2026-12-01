import csv, sys
rows = list(csv.DictReader(open(sys.argv[1])))
fr = sys.argv[2].split(',') if len(sys.argv) > 2 else [str(i) for i in range(0, 150)]
print('frame meth gt_vis val toolD closeD ang sym flip_180_tool gap_gt gap_err pad_err cand')
for r in rows:
    if r['side'] == 'right' and r['frame'] in fr:
        print(f"{r['frame']:>4} {r['method'][:6]:<6} {r['gt_visible'][0]} {r['method_valid'][0]} "
              f"{float(r['tool_axis_dot_gt']):+.4f} {float(r['closing_axis_dot_gt']):+.4f} "
              f"{float(r['pad_angle_deg']):6.1f} {float(r['roll_sym_angle_deg']):6.1f} "
              f"{r['flip_180_tool'][0]} {float(r['grip_inner_gap_gt_mm']):6.1f} "
              f"{float(r['grip_gap_err_mm']):+6.1f} {float(r['pad_pos_err_mm']):6.1f} {r['ef3r_contact_candidate'][0]}")
