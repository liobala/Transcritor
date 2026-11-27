# 🎙️ Transcritor de áudio e vídeo

App local que transcreve a fala de arquivos de áudio e vídeo e gera texto (`.txt`) e legenda (`.srt`). Feito com [faster-whisper](https://github.com/SYSTRAN/faster-whisper) e [Gradio](https://www.gradio.app/). Não precisa de chave de API.

## Recursos

- Upload de áudio ou vídeo pelo navegador
- Escolha do modelo Whisper (de `tiny` a `large-v3`)
- Português, inglês, espanhol ou detecção automática
- Campo para nomes e termos do áudio
- Usa GPU NVIDIA quando disponível

## Como rodar

```bash
pip install -r requirements.txt
python app.py
```

Na primeira transcrição com cada modelo, ele é baixado da internet.
