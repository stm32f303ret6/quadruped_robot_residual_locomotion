# walking, realistic servos, stage 2 (intermediate)

Stage 2 of `runs/warp_gait_motor_final_20261205_084550` (see its NOTES.md): adds yaw-rate tracking (`--yaw-weight 1.0`) to stop the curved walk. Walks straight, but speed tracking got worse (RMSE 0.037 m/s on rough terrain); stage 3 fixes that. Use the final run.
