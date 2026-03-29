from pathlib import Path

import librosa
import numpy as np

from pipeline.models import EnergyPeak, ProsodyFeatures


class ProsodyAnalyzer:
    def __init__(self, hop_length: int = 512, sr: int = 22050):
        self._hop_length = hop_length
        self._sr = sr

    def analyze(self, audio_path: Path) -> ProsodyFeatures:
        y, sr = librosa.load(str(audio_path), sr=self._sr)

        energy_peaks = self._detect_energy_peaks(y, sr)
        pitch_contour = self._extract_pitch(y, sr)
        pauses = self._detect_pauses(y, sr)
        speech_rate = self._estimate_speech_rate(y, sr)

        return ProsodyFeatures(
            energy_peaks=energy_peaks,
            pitch_contour=pitch_contour,
            pauses=pauses,
            speech_rate=speech_rate,
        )

    def _detect_energy_peaks(self, y: np.ndarray, sr: int) -> list[EnergyPeak]:
        rms = librosa.feature.rms(y=y, hop_length=self._hop_length)[0]
        times = librosa.frames_to_time(np.arange(len(rms)), sr=sr, hop_length=self._hop_length)

        mean_rms = np.mean(rms)
        std_rms = np.std(rms)
        threshold = mean_rms + 1.5 * std_rms

        peaks = []
        i = 0
        while i < len(rms):
            if rms[i] > threshold:
                peak_start = i
                peak_val = rms[i]
                peak_idx = i
                while i < len(rms) and rms[i] > mean_rms:
                    if rms[i] > peak_val:
                        peak_val = rms[i]
                        peak_idx = i
                    i += 1
                peaks.append(
                    EnergyPeak(
                        time=float(times[peak_idx]),
                        intensity=float(peak_val / mean_rms) if mean_rms > 0 else 0.0,
                    )
                )
            else:
                i += 1

        return peaks

    def _extract_pitch(self, y: np.ndarray, sr: int) -> list[tuple[float, float]]:
        f0, voiced_flag, _ = librosa.pyin(
            y,
            fmin=librosa.note_to_hz("C2"),
            fmax=librosa.note_to_hz("C7"),
            sr=sr,
            hop_length=self._hop_length,
        )
        times = librosa.frames_to_time(np.arange(len(f0)), sr=sr, hop_length=self._hop_length)

        contour = []
        for t, freq, voiced in zip(times, f0, voiced_flag):
            if voiced and not np.isnan(freq):
                contour.append((float(t), float(freq)))

        return contour

    def _detect_pauses(self, y: np.ndarray, sr: int, min_pause_sec: float = 0.3) -> list[tuple[float, float]]:
        rms = librosa.feature.rms(y=y, hop_length=self._hop_length)[0]
        times = librosa.frames_to_time(np.arange(len(rms)), sr=sr, hop_length=self._hop_length)

        silence_threshold = np.percentile(rms, 15)
        min_pause_frames = int(min_pause_sec * sr / self._hop_length)

        pauses = []
        silent_start = None

        for i, val in enumerate(rms):
            if val < silence_threshold:
                if silent_start is None:
                    silent_start = i
            else:
                if silent_start is not None and (i - silent_start) >= min_pause_frames:
                    pauses.append((float(times[silent_start]), float(times[i])))
                silent_start = None

        return pauses

    def _estimate_speech_rate(self, y: np.ndarray, sr: int, window_sec: float = 5.0) -> list[tuple[float, float]]:
        onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=self._hop_length)
        times = librosa.frames_to_time(np.arange(len(onset_env)), sr=sr, hop_length=self._hop_length)

        window_frames = int(window_sec * sr / self._hop_length)
        rates = []

        for i in range(0, len(onset_env), window_frames // 2):
            chunk = onset_env[i : i + window_frames]
            if len(chunk) < window_frames // 2:
                break
            onsets = librosa.onset.onset_detect(onset_envelope=chunk, sr=sr, hop_length=self._hop_length)
            chunk_duration = len(chunk) * self._hop_length / sr
            rate = len(onsets) / chunk_duration if chunk_duration > 0 else 0
            mid_time = float(times[min(i + window_frames // 2, len(times) - 1)])
            rates.append((mid_time, rate))

        return rates
