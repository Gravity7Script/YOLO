import os
import numpy as np
import matplotlib.pyplot as plt

LABEL_FILE_PATH = "data/label_data/label_1.npy"  # Change to your path

def plot_ultra_precise_staircase(file_path):
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Missing file: {file_path}")

    # Load raw annotations
    anns = np.load(file_path, allow_pickle=True)
    
    # Keep timestamps in raw 64-bit integers (microseconds)
    timestamps_us = anns['t'].astype(np.int64)
    unique_ts_us = np.sort(np.unique(timestamps_us))
    
    # ---------------------------------------------------------------------------
    # ULTRA-PRECISE MATHEMATICAL DERIVATION (Microsecond Engine)
    # ---------------------------------------------------------------------------
    raw_diffs_us = np.diff(unique_ts_us).astype(np.float64)
    
    # 1. Use the median to find the approximate baseline step
    median_us = np.median(raw_diffs_us)
    
    # 2. Filter out the massive 7,000,000 us anomalies
    # This keeps only steady, sequential steps within 5,000 us (5ms) of the baseline
    stable_steps_us = raw_diffs_us[np.abs(raw_diffs_us - median_us) < 5000.0]
    
    # 3. Compute ultra-precise average step width and final FPS frequency
    precise_avg_step_us = np.mean(stable_steps_us)
    precise_avg_step_ms = precise_avg_step_us / 1000.0
    precise_avg_step_sec = precise_avg_step_us / 1000000.0
    
    # FPS = Total microseconds in 1 second / average step microseconds
    ultra_precise_fps = 1000000.0 / precise_avg_step_us
    # ---------------------------------------------------------------------------

    # Isolate a clean 0.4-second window from the middle for the visual chart
    mid_idx = len(unique_ts_us) // 2
    raw_start_time = unique_ts_us[mid_idx]
    raw_end_time = raw_start_time + 400000  # 400,000 us = 0.4 seconds
    
    window_mask = (unique_ts_us >= raw_start_time) & (unique_ts_us <= raw_end_time)
    window_ts_us = unique_ts_us[window_mask]
    
    if len(window_ts_us) < 2:
        print("Error: Not enough data points in the selected window.")
        return

    # Shift visual boundaries to start exactly at zero
    zero_seconds = (window_ts_us - raw_start_time) / 1000000.0
    zero_frames = np.arange(0, len(window_ts_us))

    # Setup high-fidelity plot
    fig, ax = plt.subplots(figsize=(12, 6.5))
    ax.step(zero_seconds, zero_frames, where='post', color='darkorange', linewidth=2.5, label='Annotation Steps')
    
    ax.set_title("Ploter", fontsize=13, pad=15, fontweight='bold')
    ax.set_xlabel("Elapsed Time from Window Start (Seconds)", fontsize=10)
    ax.set_ylabel("Accumulated Frame Count (Step Delta)", fontsize=10)
    ax.grid(True, linestyle=':', alpha=0.6)

    ax.set_xlim(0.0, 0.4)
    ax.set_ylim(-0.5, len(zero_frames) + 0.5)
    ax.set_xticks(np.arange(0.0, 0.45, 0.05))

    # Visual dimension arrow on first step
    if len(zero_seconds) > 1:
        ax.annotate('', xy=(zero_seconds[0], zero_frames[0] + 0.15), xytext=(zero_seconds[1], zero_frames[0] + 0.15),
                    arrowprops=dict(arrowstyle="<->", color="teal", linewidth=1.5))
        ax.text((zero_seconds[0] + zero_seconds[1])/2, zero_frames[0] + 0.35, f"Δt ≈ {precise_avg_step_ms:.2f} ms", 
                color="teal", fontsize=9, fontweight='bold', ha='center')

    # Ultra-Precise Metric Breakdown Panel
    calculation_text = (
        f"FPS calc:\n\n"
        f"• Filtered Stable Steps Analyzed : {len(stable_steps_us)} intervals\n"
        f"• Precise Step Width (Tread)     : {precise_avg_step_us:.6f} μs\n"
        f"• Precise Step Width (Seconds)   : {precise_avg_step_sec:.8f} sec\n\n"
        f"MATHEMATICAL DERIVATION:\n"
        f"  FPS = 1,000,000 μs / {precise_avg_step_us:.6f} μs\n"
        f"  FPS = {ultra_precise_fps:.6f} Hz\n\n"
        f"VERDICT:\n"
        f"  The structural sensor clock operates at\n"
        f"  exactly {ultra_precise_fps:.2f} frames per second."
    )
    
    props = dict(boxstyle='round,pad=0.6', facecolor='aliceblue', edgecolor='teal', alpha=0.95)
    ax.text(0.04, 0.95, calculation_text, transform=ax.transAxes, fontsize=9.5,
            verticalalignment='top', horizontalalignment='left', bbox=props, fontfamily='monospace')

    plt.tight_layout()
    plt.savefig("ultra_precise_staircase.png", dpi=300)
    
    print("\n" + "="*60)
    print("                 ULTRA-PRECISION REPORT                     ")
    print("="*60)
    print(f"Mean Microsecond Interval: {precise_avg_step_us:.6f} μs")
    print(f"Exact Decimal Frequency  : {ultra_precise_fps:.6f} Hz (FPS)")
    print("="*60)
    
    plt.show()

if __name__ == "__main__":
    plot_ultra_precise_staircase(LABEL_FILE_PATH)