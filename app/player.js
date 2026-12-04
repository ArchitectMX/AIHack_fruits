export default function ({parentElement, data}) {
    const root = parentElement.querySelector(".voice");
    const play = root.querySelector(".play");
    const speed = root.querySelector(".speed");
    const title = root.querySelector("strong");
    const time = root.querySelector("small");
    const seek = root.querySelector("input");
    const wave = root.querySelector(".wave");
    const audio = new Audio("data:audio/wav;base64," + data.audio);
    root.title = data.text;
    root.querySelector(".transcript").textContent = data.text;
    wave.replaceChildren(...data.peaks.map(height => {
        const bar = document.createElement("i");
        bar.style.height = height + "%";
        return bar;
    }));
    function render() {
        const duration = audio.duration || 0;
        const progress = duration ? audio.currentTime / duration : 0;
        const seconds = Math.ceil(duration - audio.currentTime);
        time.textContent = Math.floor(seconds / 60) + ":" + String(seconds % 60).padStart(2, "0");
        seek.value = progress * 100;
        for (const [idx, bar] of [...wave.children].entries()) {
            bar.classList.toggle("played", idx < progress * wave.childElementCount);
        }
        const playing = !audio.paused;
        const label = playing ? "Пауза" : audio.ended ? "Повторить" : progress ? "Продолжить" : "Озвучить";
        title.textContent = label;
        play.setAttribute("aria-label", label);
        play.classList.toggle("playing", playing);
    }
    function failed() {
        title.textContent = "Нет звука";
        root.querySelector(".transcript").classList.add("visible");
    }
    play.onclick = () => audio.paused ? audio.play().catch(failed) : audio.pause();
    seek.oninput = () => {
        if (audio.duration) audio.currentTime = audio.duration * seek.value / 100;
    };
    speed.onclick = () => {
        const rates = [1, 1.25, 1.5, 0.8];
        audio.playbackRate = rates[(rates.indexOf(audio.playbackRate) + 1) % rates.length];
        speed.textContent = audio.playbackRate + "×";
        speed.setAttribute("aria-label", "Скорость " + speed.textContent);
    };
    audio.onloadedmetadata = audio.ontimeupdate = audio.onplay = audio.onpause = audio.onended = render;
    audio.onerror = failed;
    render();
    return () => {
        audio.onloadedmetadata = audio.ontimeupdate = audio.onplay = audio.onpause = audio.onended = audio.onerror = null;
        audio.pause();
        audio.removeAttribute("src");
        audio.load();
    };
}
