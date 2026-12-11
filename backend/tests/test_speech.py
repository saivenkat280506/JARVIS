"""Speech text normalisation before synthesis, and recogniser settings."""
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from voice.stt import SpeechToTextEngine
from voice.tts import TextToSpeechEngine, prepare_for_speech, voice_text

CASES = [
    ("**Done** ✅ Sent it 🎉", "Done Sent it"),
    ("Paris is the capital [1][2].【4†source】", "Paris is the capital."),
    ("Water boils.[^1]", "Water boils."),
    ("See https://www.github.com/a_b/c?q=1.", "See github.com."),
    ("Read [the docs](https://example.com/x_(y)) now", "Read the docs now"),
    ("Open garage_music.mp3", "Open garage music.mp3"),
    ("Meet at 15:30.", "Meet at 3 30 PM."),
    ("Wake at 9:05 am", "Wake at 9 oh 5 AM"),
    ("At 5:00 p.m. today", "At 5 PM today"),
    ("It's 1:53:07 PM IST.", "It's 1 53 PM IST."),
    ("Due 2026-12-04.", "Due 4th December 2026."),
    ("Due 21/01/2027", "Due 21st January 2027"),
    ("On Dec 4 or 5 Jan", "On December 4 or 5 January"),
    ("Battery 45%", "Battery 45 percent"),
    ("It is -5°C, wind 12 km/h", "It is minus 5 degrees Celsius, wind 12 kilometres per hour"),
    ("1 GB of 16GB, 1 km/h", "1 gigabyte of 16 gigabytes, 1 kilometre per hour"),
    ("It costs ₹1,50,000.", "It costs 1 lakh 50 thousand rupees."),
    ("Rs. 99.50 only", "99 rupees and 50 paise only"),
    ("₹2.5 crores and $5 million", "2.5 crore rupees and 5 million dollars"),
    ("Pay $1 now", "Pay 1 dollar now"),
    ("The ticket is Rs.", "The ticket is rupees."),
    ("Call +91 98765 43210.", "Call plus nine one, nine eight seven six five, four three two one zero."),
    ("Call 9876543210", "Call nine eight seven six five, four three two one zero"),
    ("Use apps, e.g. Notes & Mail, etc.", "Use apps, for example, Notes and Mail, et cetera."),
    ("| Name | Age |\n|---|---|\n| Asha | 30 |", "Name , Age. Asha , 30."),
]


@pytest.mark.parametrize("raw,spoken", CASES)
def test_spoken_text(raw, spoken):
    result = prepare_for_speech(raw)
    assert result.replace(" ,", ",") == spoken.replace(" ,", ",")
    assert prepare_for_speech(result) == result


@pytest.mark.parametrize("text", [
    "In 2026 there were 1234567 files.", "The ratio is 16:9.", "Version 3.11.2 is out.",
    "I am 5 minutes away.", "Chapter [Draft] is ready.", "It took 1:23:45 overall.",
])
def test_ordinary_text_is_untouched(text):
    assert prepare_for_speech(text) == text


def test_synthesis_receives_spoken_text():
    engine = TextToSpeechEngine()
    engine._model = MagicMock(sample_rate=24000)
    engine._model.generate_audio.return_value = torch.zeros(10)
    engine._voice_state = {}
    engine.synthesize("Battery 45% 🔋")
    assert engine._model.generate_audio.call_args.args[1] == "Battery forty five percent"


@pytest.mark.parametrize("seconds,untimed", [(2, True), (40, False)])
def test_recogniser_settings(seconds, untimed):
    engine = SpeechToTextEngine()
    engine._model = MagicMock()
    engine._model.transcribe.return_value = ([], MagicMock())
    engine.transcribe_audio(np.full(16000 * seconds, 0.1, dtype=np.float32))
    options = engine._model.transcribe.call_args.kwargs
    assert options["beam_size"] == 3
    assert options["without_timestamps"] is untimed
    assert options["vad_filter"] is True


def test_contacts_survive_the_vocabulary_cap(monkeypatch, tmp_path):
    import bridge

    facts = [{"fact": " ".join(f"Word{chr(97 + i)}x" for i in range(26)).replace("Word", "Fact")}]
    monkeypatch.setattr(bridge.default_memory_store, "all", lambda: facts)
    monkeypatch.setattr(bridge.settings, "data_dir", tmp_path)
    monkeypatch.setattr(bridge, "saved_contacts", lambda: {"aaravi": "+91 90000 00000"})
    prompt = bridge._speech_vocabulary()
    assert prompt.index("Factax") < prompt.index("Aaravi")


@pytest.mark.parametrize("raw,said", [
    ("An MP4 in 4K", "An MP four in four K"),
    ("Music of the 1990s", "Music of the nineteen nineties"),
    ("It took 1.5s", "It took one point five seconds"),
    ("Open 24/7", "Open twenty four seven"),
    ("Due 4 December", "Due fourth December"),
    ("The ratio is 16:9.", "The ratio is sixteen to nine."),
    ("That makes 4410.", "That makes four thousand four hundred and ten."),
    ("He was born in 1947.", "He was born in nineteen forty seven."),
    ("There were 1500 users.", "There were one thousand five hundred users."),
    ("36 x 25 = 900", "thirty six times twenty five equals nine hundred"),
    ("It is 3.14.", "It is three point one four."),
    ("Version 3.14.0", "Version three point fourteen point zero"),
    ("The 21st century", "The twenty first century"),
    ("Pages 10-20", "Pages ten to twenty"),
    ("Rated 4.5/5", "Rated four point five out of five"),
    ("It is 6:05 PM", "It is six oh five PM"),
    ("About 8,100,000 people", "About eight million one hundred thousand people"),
    ("Population 1,50,000", "Population one lakh fifty thousand"),
    ("Temperature -5", "Temperature minus five"),
    ("Call 9876543210", "Call nine eight seven six five, four three two one zero"),
])
def test_numbers_are_given_to_the_voice_in_words(raw, said):
    assert voice_text(raw) == said
    assert voice_text(said) == said
