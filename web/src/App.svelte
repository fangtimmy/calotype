<script>
  import { onMount } from "svelte";

  let session = $state(null);
  let edit = $state(null);
  let preset = $state("custom");
  let previewUrl = $state("");
  let before = $state(false);
  let loading = $state(false);
  let error = $state("");
  let exporting = $state(false);
  let exportResult = $state(null);
  let quality = $state(95);
  let maxSize = $state("full");
  let outputSharpen = $state(20);
  let histogramCanvas = $state(null);
  let requestId = 0;
  let controller = null;

  const groups = [
    {
      id: "white_balance",
      title: "白平衡",
      open: true,
      items: [
        { path: ["white_balance", "temperature"], label: "色温", min: -100, max: 100, step: 1 },
        { path: ["white_balance", "tint"], label: "色调", min: -100, max: 100, step: 1 },
      ],
    },
    {
      id: "basic",
      title: "基础",
      open: true,
      items: [
        { path: ["basic", "exposure"], label: "曝光", min: -5, max: 5, step: 0.01 },
        { path: ["basic", "brightness"], label: "亮度", min: -100, max: 100, step: 1 },
        { path: ["basic", "contrast"], label: "对比度", min: -100, max: 100, step: 1 },
        { path: ["basic", "highlights"], label: "高光", min: -100, max: 100, step: 1 },
        { path: ["basic", "shadows"], label: "阴影", min: -100, max: 100, step: 1 },
        { path: ["basic", "whites"], label: "白色色阶", min: -100, max: 100, step: 1 },
        { path: ["basic", "blacks"], label: "黑色色阶", min: -100, max: 100, step: 1 },
      ],
    },
    {
      id: "presence",
      title: "存在感",
      open: true,
      items: [
        { path: ["presence", "texture"], label: "纹理", min: -100, max: 100, step: 1 },
        { path: ["presence", "clarity"], label: "清晰度", min: -100, max: 100, step: 1 },
        { path: ["presence", "dehaze"], label: "去雾", min: -100, max: 100, step: 1 },
        { path: ["presence", "vibrance"], label: "鲜艳度", min: -100, max: 100, step: 1 },
        { path: ["presence", "saturation"], label: "饱和度", min: -100, max: 100, step: 1 },
        { path: ["presence", "brilliance"], label: "亮丽", min: -100, max: 100, step: 1 },
      ],
    },
    {
      id: "curve",
      title: "参数曲线",
      open: false,
      items: [
        { path: ["tone_curve", "parametric", "shadows"], label: "阴影", min: -100, max: 100, step: 1 },
        { path: ["tone_curve", "parametric", "darks"], label: "暗部", min: -100, max: 100, step: 1 },
        { path: ["tone_curve", "parametric", "lights"], label: "亮部", min: -100, max: 100, step: 1 },
        { path: ["tone_curve", "parametric", "highlights"], label: "高光", min: -100, max: 100, step: 1 },
      ],
    },
    {
      id: "detail",
      title: "细节",
      open: false,
      items: [
        { path: ["detail", "sharpen_amount"], label: "锐化数量", min: 0, max: 150, step: 1 },
        { path: ["detail", "sharpen_radius"], label: "锐化半径", min: 0.1, max: 3, step: 0.05 },
        { path: ["detail", "sharpen_detail"], label: "锐化细节", min: 0, max: 100, step: 1 },
        { path: ["detail", "sharpen_masking"], label: "锐化蒙版", min: 0, max: 100, step: 1 },
        { path: ["detail", "nr_luminance"], label: "明度降噪", min: 0, max: 100, step: 1 },
        { path: ["detail", "nr_chroma"], label: "色彩降噪", min: 0, max: 100, step: 1 },
      ],
    },
    {
      id: "effects",
      title: "效果",
      open: false,
      items: [
        { path: ["effects", "vignette_amount"], label: "暗角数量", min: -100, max: 100, step: 1 },
        { path: ["effects", "vignette_midpoint"], label: "暗角中点", min: 0, max: 100, step: 1 },
        { path: ["effects", "vignette_feather"], label: "暗角羽化", min: 0, max: 100, step: 1 },
        { path: ["effects", "vignette_highlights"], label: "高光保护", min: 0, max: 100, step: 1 },
        { path: ["effects", "grain_amount"], label: "颗粒数量", min: 0, max: 100, step: 1 },
        { path: ["effects", "grain_size"], label: "颗粒大小", min: 0, max: 100, step: 1 },
        { path: ["effects", "grain_roughness"], label: "颗粒粗糙", min: 0, max: 100, step: 1 },
      ],
    },
  ];

  const hslBands = [
    { key: "red", label: "红" },
    { key: "orange", label: "橙" },
    { key: "yellow", label: "黄" },
    { key: "green", label: "绿" },
    { key: "aqua", label: "青" },
    { key: "blue", label: "蓝" },
    { key: "purple", label: "紫" },
    { key: "magenta", label: "洋红" },
  ];

  const hslFields = [
    { key: "hue", label: "色相" },
    { key: "saturation", label: "饱和" },
    { key: "luminance", label: "明度" },
  ];

  const zones = [
    { key: "shadows", label: "阴影" },
    { key: "midtones", label: "中间调" },
    { key: "highlights", label: "高光" },
  ];

  const gradingFields = [
    { key: "hue", label: "色相", min: 0, max: 360, step: 1 },
    { key: "saturation", label: "饱和", min: 0, max: 100, step: 1 },
    { key: "luminance", label: "明度", min: -100, max: 100, step: 1 },
  ];

  const cropOptions = [
    { label: "全画幅", value: null },
    { label: "2.39:1 宽银幕", value: [0.08, 0.12, 0.92, 0.647] },
    { label: "16:9 · 去前景", value: [0.062, 0.06, 0.938, 0.8] },
    { label: "16:9 · 轻裁", value: [0.0, 0.06, 1.0, 0.94] },
  ];

  const labels = {
    "dsc00095-natural": "自然",
    "dsc00095-cinematic": "电影感 · 宽银幕",
    "dsc00095-cinematic-soft": "电影感 · 柔和",
    "dsc00095-cinematic-16x9": "电影感 · 16:9",
    "dsc00095-clean": "清爽",
  };

  let displaySrc = $derived(
    session ? (before ? session.proxy_url : previewUrl || session.proxy_url) : "",
  );

  function clone(value) {
    return JSON.parse(JSON.stringify(value));
  }

  function deepMerge(base, extra) {
    if (Array.isArray(base) || Array.isArray(extra)) return extra ?? base;
    if (base && extra && typeof base === "object" && typeof extra === "object") {
      const result = { ...base };
      for (const [key, value] of Object.entries(extra)) {
        result[key] = deepMerge(base[key], value);
      }
      return result;
    }
    return extra ?? base;
  }

  function getValue(path) {
    let value = edit;
    for (const key of path) {
      if (value == null) return 0;
      value = value[key];
    }
    return typeof value === "number" ? value : 0;
  }

  function setValue(path, value) {
    let target = edit;
    for (let i = 0; i < path.length - 1; i += 1) target = target[path[i]];
    target[path[path.length - 1]] = Number(value);
    preset = "custom";
  }

  function getBool(path) {
    let value = edit;
    for (const key of path) value = value?.[key];
    return Boolean(value);
  }

  function setBool(path, value) {
    let target = edit;
    for (let i = 0; i < path.length - 1; i += 1) target = target[path[i]];
    target[path[path.length - 1]] = Boolean(value);
    preset = "custom";
  }

  function presetLabel(key) {
    return labels[key] ?? key;
  }

  function formatValue(item) {
    const value = getValue(item.path);
    if (item.step < 0.1) return value.toFixed(2);
    if (item.step < 1) return value.toFixed(1);
    return String(Math.round(value));
  }

  function applyPreset() {
    if (preset === "custom") return;
    const source = session?.presets?.[preset];
    if (source) edit = clone(source);
  }

  function reset() {
    edit = clone(session.identity);
    preset = "custom";
  }

  function applyCrop(value) {
    edit.geometry.crop = value;
    preset = "custom";
  }

  function cropEquals(left, right) {
    return JSON.stringify(left) === JSON.stringify(right);
  }

  function savePresetFile() {
    const blob = new Blob([JSON.stringify(edit, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = "photolab-preset.json";
    link.click();
    URL.revokeObjectURL(url);
  }

  async function loadPresetFile(event) {
    const file = event.currentTarget.files?.[0];
    if (!file) return;
    try {
      const parsed = JSON.parse(await file.text());
      edit = deepMerge(clone(session.identity), parsed);
      preset = "custom";
      error = "";
    } catch (err) {
      error = `预设读取失败：${err}`;
    }
    event.currentTarget.value = "";
  }

  async function requestPreview(payload) {
    const id = ++requestId;
    controller?.abort();
    controller = new AbortController();
    loading = true;
    try {
      const response = await fetch("/api/preview", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: payload,
        signal: controller.signal,
      });
      if (!response.ok) throw new Error(await response.text());
      const blob = await response.blob();
      if (id !== requestId) return;
      if (previewUrl) URL.revokeObjectURL(previewUrl);
      previewUrl = URL.createObjectURL(blob);
      const image = new Image();
      image.onload = () => drawHistogram(image);
      image.src = previewUrl;
      error = "";
    } catch (err) {
      if (err.name !== "AbortError" && id === requestId) error = String(err);
    } finally {
      if (id === requestId) loading = false;
    }
  }

  function drawHistogram(image) {
    if (!histogramCanvas) return;
    const width = 256;
    const height = 128;
    const offscreen = document.createElement("canvas");
    offscreen.width = width;
    offscreen.height = height;
    const context = offscreen.getContext("2d");
    context.drawImage(image, 0, 0, width, height);
    const pixels = context.getImageData(0, 0, width, height).data;
    const bins = new Array(64).fill(0);
    for (let i = 0; i < pixels.length; i += 4) {
      const luma =
        (0.2126 * pixels[i] + 0.7152 * pixels[i + 1] + 0.0722 * pixels[i + 2]) / 255;
      bins[Math.min(63, Math.max(0, Math.floor(luma * 64)))] += 1;
    }
    const max = Math.max(...bins, 1);
    const canvas = histogramCanvas;
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.fillStyle = "#09090b";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.fillStyle = "#d4d4d8";
    for (let i = 0; i < bins.length; i += 1) {
      const barHeight = (bins[i] / max) * (canvas.height - 6);
      const x = (i / bins.length) * canvas.width;
      const barWidth = canvas.width / bins.length;
      ctx.fillRect(x, canvas.height - barHeight, Math.max(1, barWidth - 1), barHeight);
    }
  }

  async function exportImage() {
    exporting = true;
    exportResult = null;
    error = "";
    try {
      const response = await fetch("/api/export", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          edit,
          quality,
          max_size: maxSize === "full" ? null : Number(maxSize),
          output_sharpen: outputSharpen,
        }),
      });
      if (!response.ok) throw new Error(await response.text());
      exportResult = await response.json();
    } catch (err) {
      error = `导出失败：${err}`;
    } finally {
      exporting = false;
    }
  }

  $effect(() => {
    if (!session || !edit) return;
    const payload = JSON.stringify(edit);
    const timer = setTimeout(() => requestPreview(payload), 90);
    return () => clearTimeout(timer);
  });

  onMount(async () => {
    try {
      const response = await fetch("/api/session");
      if (!response.ok) throw new Error(await response.text());
      session = await response.json();
      const natural = Object.keys(session.presets).find((key) => key.includes("natural"));
      preset = natural ?? Object.keys(session.presets)[0] ?? "custom";
      edit =
        preset === "custom"
          ? clone(session.identity)
          : clone(session.presets[preset]);
    } catch (err) {
      error = `无法连接本地服务：${err}`;
    }
  });
</script>

<div class="flex h-full min-h-0 flex-col bg-zinc-950 text-zinc-200">
  <header class="flex shrink-0 items-center justify-between border-b border-zinc-800 px-4 py-2.5">
    <div class="flex items-baseline gap-3">
      <span class="text-sm font-semibold tracking-wide">photolab</span>
      <span class="text-xs text-zinc-500">{session?.source ?? "loading"}</span>
    </div>
    {#if session}
      <div class="flex items-center gap-4 text-[11px] text-zinc-500">
        <span>{session.info.width} × {session.info.height}</span>
        <span>{session.info.megapixels} MP</span>
        <span>平均亮度 {session.info.luminance.mean}</span>
        <span>饱和度 {session.info.saturation.mean}</span>
      </div>
    {/if}
  </header>

  {#if error}
    <div class="shrink-0 border-b border-red-900/60 bg-red-950/40 px-4 py-2 text-xs text-red-300">
      {error}
    </div>
  {/if}

  <main class="flex min-h-0 flex-1 flex-col lg:flex-row">
    <section class="flex min-h-0 min-w-0 flex-1 flex-col bg-black">
      <div class="relative flex min-h-0 flex-1 items-center justify-center overflow-hidden p-3">
        {#if displaySrc}
          <img
            src={displaySrc}
            alt="预览"
            class="max-h-full max-w-full object-contain shadow-2xl"
          />
        {:else}
          <div class="spinner"></div>
        {/if}

        {#if before}
          <div class="absolute left-3 top-3 rounded bg-black/70 px-2 py-1 text-[11px] text-zinc-300">
            原图
          </div>
        {/if}

        {#if loading}
          <div class="absolute right-3 top-3 flex items-center gap-2 rounded bg-black/70 px-2.5 py-1.5 text-[11px] text-zinc-300">
            <div class="spinner"></div>
            渲染中
          </div>
        {/if}

        <button
          class="btn absolute bottom-3 left-1/2 -translate-x-1/2 bg-black/70"
          onpointerdown={() => (before = true)}
          onpointerup={() => (before = false)}
          onpointerleave={() => (before = false)}
          onpointercancel={() => (before = false)}
        >
          按住看原图
        </button>
      </div>

      <div class="shrink-0 border-t border-zinc-800 px-3 pb-2 pt-2">
        <div class="mb-1 flex justify-between text-[10px] uppercase tracking-wider text-zinc-600">
          <span>亮度分布</span>
          <span>{session ? `P1 ${session.info.luminance.p1} · P99 ${session.info.luminance.p99}` : ""}</span>
        </div>
        <canvas
          bind:this={histogramCanvas}
          width="640"
          height="96"
          class="h-20 w-full rounded bg-zinc-950"
        ></canvas>
      </div>
    </section>

    <aside class="flex w-full shrink-0 flex-col border-t border-zinc-800 bg-zinc-950 lg:w-[430px] lg:border-l lg:border-t-0">
      {#if session && edit}
        <div class="shrink-0 space-y-2 border-b border-zinc-800 p-3">
          <div class="flex flex-wrap items-center gap-2">
            <select bind:value={preset} onchange={applyPreset} aria-label="预设" class="min-w-32 flex-1">
              <option value="custom">自定义</option>
              {#each Object.keys(session.presets) as key}
                <option value={key}>{presetLabel(key)}</option>
              {/each}
            </select>
            <button class="btn" onclick={reset}>重置</button>
            <button class="btn" onclick={savePresetFile}>保存</button>
            <label class="btn cursor-pointer">
              载入
              <input
                type="file"
                accept="application/json,.json"
                class="hidden"
                onchange={loadPresetFile}
              />
            </label>
          </div>

          <div class="grid grid-cols-2 gap-1.5">
            {#each cropOptions as option}
              <button
                class="btn text-[11px]"
                class:btn-active={cropEquals(edit.geometry.crop, option.value)}
                onclick={() => applyCrop(option.value)}
              >
                {option.label}
              </button>
            {/each}
          </div>
        </div>

        <div class="min-h-0 flex-1 overflow-y-auto px-3 pb-5">
          {#each groups as group}
            <details open={group.open} class="border-b border-zinc-900 py-2">
              <summary class="py-1 text-[11px] font-medium uppercase tracking-wider text-zinc-400">
                {group.title}
              </summary>
              <div class="space-y-2.5 pt-2">
                {#each group.items as item}
                  <div>
                    <div class="slider-label">
                      <span>{item.label}</span>
                      <span class="slider-value">{formatValue(item)}</span>
                    </div>
                    <div class="flex items-center gap-2">
                      <input
                        type="range"
                        min={item.min}
                        max={item.max}
                        step={item.step}
                        value={getValue(item.path)}
                        aria-label={item.label}
                        oninput={(event) => setValue(item.path, event.currentTarget.value)}
                      />
                      <input
                        type="number"
                        min={item.min}
                        max={item.max}
                        step={item.step}
                        value={formatValue(item)}
                        aria-label={`${item.label}数值`}
                        class="w-16 shrink-0"
                        oninput={(event) =>
                          setValue(item.path, event.currentTarget.value)}
                      />
                    </div>
                  </div>
                {/each}
              </div>
            </details>
          {/each}

          <details class="border-b border-zinc-900 py-2">
            <summary class="py-1 text-[11px] font-medium uppercase tracking-wider text-zinc-400">
              颜色混合器
            </summary>
            <div class="space-y-2.5 pt-2">
              {#each hslBands as band}
                <div class="grid grid-cols-[2.2rem_1fr] items-center gap-2">
                  <div class="text-[11px] text-zinc-400">{band.label}</div>
                  <div class="grid grid-cols-3 gap-2">
                    {#each hslFields as field}
                      {@const path = ["color_mixer", band.key, field.key]}
                      <div>
                        <div class="slider-label text-[10px]">
                          <span>{field.label}</span>
                          <span class="slider-value">{getValue(path)}</span>
                        </div>
                        <input
                          type="range"
                          min="-100"
                          max="100"
                          step="1"
                          value={getValue(path)}
                          aria-label={`${band.label}${field.label}`}
                          oninput={(event) => setValue(path, event.currentTarget.value)}
                        />
                      </div>
                    {/each}
                  </div>
                </div>
              {/each}
            </div>
          </details>

          <details class="border-b border-zinc-900 py-2">
            <summary class="py-1 text-[11px] font-medium uppercase tracking-wider text-zinc-400">
              颜色分级
            </summary>
            <div class="space-y-3 pt-2">
              {#each zones as zone}
                <div class="grid grid-cols-[2.6rem_1fr] items-center gap-2">
                  <div class="text-[11px] text-zinc-400">{zone.label}</div>
                  <div class="grid grid-cols-3 gap-2">
                    {#each gradingFields as field}
                      {@const path = ["color_grading", zone.key, field.key]}
                      <div>
                        <div class="slider-label text-[10px]">
                          <span>{field.label}</span>
                          <span class="slider-value">{getValue(path)}</span>
                        </div>
                        <input
                          type="range"
                          min={field.min}
                          max={field.max}
                          step={field.step}
                          value={getValue(path)}
                          aria-label={`${zone.label}${field.label}`}
                          oninput={(event) => setValue(path, event.currentTarget.value)}
                        />
                      </div>
                    {/each}
                  </div>
                </div>
              {/each}
              <div class="grid grid-cols-2 gap-3">
                {#each [{ path: ["color_grading", "blending"], label: "混合", min: 0, max: 100 }, { path: ["color_grading", "balance"], label: "平衡", min: -100, max: 100 }] as item}
                  <div>
                    <div class="slider-label"><span>{item.label}</span><span class="slider-value">{getValue(item.path)}</span></div>
                    <input
                      type="range"
                      min={item.min}
                      max={item.max}
                      step="1"
                      value={getValue(item.path)}
                      aria-label={item.label}
                      oninput={(event) => setValue(item.path, event.currentTarget.value)}
                    />
                  </div>
                {/each}
              </div>
            </div>
          </details>

          <details class="border-b border-zinc-900 py-2">
            <summary class="py-1 text-[11px] font-medium uppercase tracking-wider text-zinc-400">
              几何
            </summary>
            <div class="space-y-3 pt-2">
              <div>
                <div class="slider-label"><span>校正角度</span><span class="slider-value">{getValue(["geometry", "angle"]).toFixed(1)}°</span></div>
                <input
                  type="range"
                  min="-45"
                  max="45"
                  step="0.1"
                  value={getValue(["geometry", "angle"])}
                  aria-label="校正角度"
                  oninput={(event) => setValue(["geometry", "angle"], event.currentTarget.value)}
                />
              </div>
              <div class="flex gap-4 text-xs text-zinc-400">
                <label class="flex items-center gap-1.5">
                  <input
                    type="checkbox"
                    checked={getBool(["geometry", "flip_horizontal"])}
                    onchange={(event) => setBool(["geometry", "flip_horizontal"], event.currentTarget.checked)}
                  />
                  水平翻转
                </label>
                <label class="flex items-center gap-1.5">
                  <input
                    type="checkbox"
                    checked={getBool(["geometry", "flip_vertical"])}
                    onchange={(event) => setBool(["geometry", "flip_vertical"], event.currentTarget.checked)}
                  />
                  垂直翻转
                </label>
              </div>
            </div>
          </details>

          <details class="py-2">
            <summary class="py-1 text-[11px] font-medium uppercase tracking-wider text-zinc-400">
              输出
            </summary>
            <div class="space-y-3 pt-2">
              <div class="grid grid-cols-2 gap-2">
                <label class="text-[11px] text-zinc-400">
                  质量
                  <input type="number" min="1" max="100" bind:value={quality} class="mt-1 w-full" />
                </label>
                <label class="text-[11px] text-zinc-400">
                  长边
                  <select bind:value={maxSize} class="mt-1 w-full">
                    <option value="full">原始尺寸</option>
                    <option value="2048">2048 px</option>
                    <option value="1600">1600 px</option>
                  </select>
                </label>
              </div>
              <div>
                <div class="slider-label"><span>输出锐化</span><span class="slider-value">{outputSharpen}</span></div>
                <input type="range" min="0" max="100" step="1" bind:value={outputSharpen} aria-label="输出锐化" />
              </div>
              <button class="btn btn-primary w-full" onclick={exportImage} disabled={exporting}>
                {exporting ? "正在导出…" : "导出全分辨率"}
              </button>
              {#if exportResult}
                <a
                  href={exportResult.url}
                  target="_blank"
                  rel="noreferrer"
                  class="block truncate text-xs text-emerald-400 underline"
                >
                  已导出：{exportResult.name}
                </a>
              {/if}
            </div>
          </details>
        </div>
      {:else}
        <div class="flex flex-1 items-center justify-center text-xs text-zinc-500">
          正在加载图片…
        </div>
      {/if}
    </aside>
  </main>
</div>
