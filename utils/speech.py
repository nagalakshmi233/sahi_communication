import os

def speak_text(text):
    try:
        os.system(
            f'powershell -c "Add-Type -AssemblyName System.Speech; '
            f'(New-Object System.Speech.Synthesis.SpeechSynthesizer).Speak(\'{text}\')"'
        )
    except:
        pass