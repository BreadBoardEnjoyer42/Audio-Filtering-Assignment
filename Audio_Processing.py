
"""
PROJECT: Vocal Isolation Digital Filter
---------------------------------------
TASK: 
Design and implement a digital filter that isolates the singer’s 
voice from a mixed audio recording by removing the instrumental 
background. 

RESEARCH & REFINEMENT:
- Research the frequency range of the singer's voice.
- Use the initial range as a starting point.
- Refine filter parameters based on specific audio content.

RECOMMENDED APPROACH: 
- Apply a band-pass filter to retain energy within the vocal range.
- Attenuate frequencies outside that band.
- Experiment with filter order and cutoff frequencies.
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.io import wavfile
from scipy.signal import butter, sosfiltfilt

def plot_combined(data, fs, rangeLow, rangeHigh):
    plt.style.use('dark_background')
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(18, 10))
# zip pairs lists together column wise
    for i, (d, s) in enumerate(zip(data, fs)):
        # Time Domain
        start_sample = int(rangeLow * s)
        stop_sample = int(rangeHigh * s)
        data_slice = d[start_sample:stop_sample]
        axisX_time = np.linspace(rangeLow, rangeHigh, num=len(data_slice))
        ax1.plot(axisX_time, data_slice, alpha=0.6, label=f'File {i + 1}')

        # Frequency
        fft_output = np.fft.rfft(d)
        fft_freq = np.fft.rfftfreq(len(d), 1/s)
        magnitude_db = 20 * np.log10(np.abs(fft_output) + 1e-6)
        ax2.semilogx(fft_freq, magnitude_db, linewidth=0.7, alpha=0.6, label=f'File {i + 1}')

    ax1.set_title(f"Time Domain: {rangeLow}s to {rangeHigh}s")
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel("Amplitude")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc='upper right')

    ax2.set_title("Frequency Domain (Power Spectrum)")
    ax2.set_xlabel("Frequency (Hz) - Log Scale")
    ax2.set_ylabel("Magnitude (dB)")
    ax2.set_xlim(20, 20000)
    ax2.grid(True, which="both", alpha=0.3)
    ax2.legend(loc='upper right')

    plt.tight_layout()
    plt.show(block=False)

def bandpass_filter(data, lowFreq, highFreq, fs, order = 5, type = 'band'):
    # Butter is just a very smooth bandpass filter
    filtered = []
    for i, (d, s) in enumerate(zip(data, fs)):
        sos = butter(order, [lowFreq, highFreq], btype = type, fs=s, output = 'sos')
        # This is supposed to fix any kind of delay in the sound that the filter can cause
        filtered.append(sosfiltfilt(sos, d))
    return filtered

fs = []
data = []

file_paths = ['InputSampleFile.wav', 'the-stains-of-time-made-with-Voicemod.wav']
fs, data, data_mono = [], [], []

for i, path in enumerate(file_paths):
    s, d = wavfile.read(path)
    fs.append(s)
    data.append(d)
    print(f'The sampling rate for file {i + 1} is {s}Hz\n')

# If the file is more than one dimension get the mean of each speaker
for file in data:
    data_mono.append(file.mean(axis=1) if file.ndim > 1 else file)


data_mono = [d.astype(np.float64) for d in data_mono]        # cast before dividing

# Normalize the data for viewing 
data_normalized = [d / np.max(np.abs(d)) for d in data_mono]

plot_combined(data_normalized, fs, 0, 5)

High = 4500 
Low = 300
order = 10

vocal_isolated = bandpass_filter(data_normalized, Low, High, fs, order=order, type = 'band')
instrumental_isolated = bandpass_filter(data_normalized, Low, High, fs, order=order, type = 'bandstop')

# Low at 200 hertz
# High at 3000 hertz
plot_combined(vocal_isolated, fs, 0, 5)
plot_combined(instrumental_isolated, fs, 0, 5)
plt.show() # So it actually leaves everything open 
wavfile.write('Isolated_Vocals_1.wav', fs[0], vocal_isolated[0].astype(np.float32))
wavfile.write('Isolated_Vocals_2.wav', fs[1], vocal_isolated[1].astype(np.float32))

wavfile.write('Isolated_Instrumentals_1.wav', fs[0], instrumental_isolated[0].astype(np.float32))
wavfile.write('Isolated_Instrumentals_2.wav', fs[1], instrumental_isolated[1].astype(np.float32))







