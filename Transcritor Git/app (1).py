"""Transcritor de áudio e vídeo (roda local, com faster-whisper + Gradio)."""
import os
import sysconfig
import tempfile
from functools import lru_cache
from pathlib import Path

import ctranslate2
import gradio as gr
from faster_whisper import WhisperModel

# No Windows, as DLLs da NVIDIA instaladas via pip precisam estar no PATH
for lib in ("cublas", "cudnn"):
    dlls = Path(sysconfig.get_paths()["purelib"]) / "nvidia" / lib / "bin"
    if dlls.is_dir():
        os.environ["PATH"] = f"{dlls}{os.pathsep}{os.environ['PATH']}"

IDIOMAS = {"Detectar automaticamente": None, "Português": "pt", "Inglês": "en", "Espanhol": "es"}


@lru_cache(maxsize=1)
def carregar_modelo(nome):
    # usa a placa NVIDIA se houver; int8_float16 economiza memória de vídeo
    if ctranslate2.get_cuda_device_count() > 0:
        device, tipo = "cuda", "int8_float16"
    else:
        device, tipo = "cpu", "int8"
    print(f"Carregando modelo {nome} em: {device.upper()}")
    return WhisperModel(nome, device=device, compute_type=tipo)


def tempo_srt(segundos):
    ms = round(segundos * 1000)
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02}:{m:02}:{s:02},{ms:03}"


def transcrever(arquivo, modelo, idioma, termos="", progresso=gr.Progress()):
    if not arquivo:
        raise gr.Error("Envie um arquivo de áudio ou vídeo primeiro.")

    progresso(0, desc="Carregando modelo (na 1ª vez ele é baixado)...")
    whisper = carregar_modelo(modelo)

    textos, legendas = [], []
    try:
        segmentos, info = whisper.transcribe(arquivo, language=IDIOMAS[idioma], vad_filter=True,
                                             beam_size=5, hotwords=termos.strip() or None)
        for i, seg in enumerate(segmentos, 1):
            texto = seg.text.strip()
            textos.append(texto)
            legendas.append(f"{i}\n{tempo_srt(seg.start)} --> {tempo_srt(seg.end)}\n{texto}\n")
            progresso(min(seg.end / info.duration, 1.0), desc="Transcrevendo...")
    except Exception as erro:
        raise gr.Error(f"Não consegui transcrever esse arquivo: {erro}")

    if not textos:
        raise gr.Error("Nenhuma fala foi encontrada no arquivo.")

    pasta = Path(tempfile.mkdtemp())
    nome = Path(arquivo).stem
    txt, srt = pasta / f"{nome}.txt", pasta / f"{nome}.srt"
    completo = " ".join(textos)
    txt.write_text(completo, encoding="utf-8")
    srt.write_text("\n".join(legendas), encoding="utf-8")
    return completo, [str(txt), str(srt)]


with gr.Blocks(title="Transcritor") as app:
    gr.Markdown("# 🎙️ Transcritor de áudio e vídeo")
    with gr.Row():
        with gr.Column():
            arquivo = gr.File(label="Áudio ou vídeo", file_types=["audio", "video"], type="filepath")
            modelo = gr.Dropdown(["tiny", "base", "small", "medium", "large-v3-turbo", "large-v3"],
                                 value="large-v3-turbo",
                                 label="Modelo (maior = mais preciso e mais lento)")
            idioma = gr.Dropdown(list(IDIOMAS), value="Português", label="Idioma")
            termos = gr.Textbox(label="Nomes e termos do áudio (opcional)",
                                placeholder="Ex.: Teresina, Piauí, machine learning")
            botao = gr.Button("Transcrever", variant="primary")
        with gr.Column():
            saida = gr.Textbox(label="Transcrição", lines=15)
            downloads = gr.File(label="Baixar TXT e SRT", file_count="multiple")
    botao.click(transcrever, [arquivo, modelo, idioma, termos], [saida, downloads])


if __name__ == "__main__":
    app.launch(inbrowser=True)
