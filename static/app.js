(() => {
  "use strict";

  const dataEl = document.getElementById("neurolab-data");
  const CONFIG = dataEl ? JSON.parse(dataEl.textContent) : {};
  const BASES_META = CONFIG.basesMeta || {};
  const ATIVACOES_PERMITIDAS = CONFIG.ativacoesPermitidas || {};
  const LIMITES_EPOCAS = CONFIG.limitesEpocas || {};
  const ROTULOS_ATIVACAO = CONFIG.rotulosAtivacao || {};

  const PRESETS = {
    iris_perceptron: {
      modelo: "perceptron",
      base: "iris",
      ativacao: "sigmoide",
      lr: "0.1",
      epocas: "50",
      batch_size: "16",
      test_size: "0.25",
      seed: "42",
      feat_x: "2",
      feat_y: "3",
      neuronio_idx: "0",
    },
    cancer_mlp: {
      modelo: "mlp",
      base: "breast_cancer",
      ativacao: "relu",
      lr: "0.05",
      epocas: "40",
      batch_size: "32",
      test_size: "0.25",
      seed: "42",
      num_camadas_ocultas: "2",
      neuronios_ocultos: "16",
      neuronio_idx: "0",
    },
    digits_cnn: {
      modelo: "cnn",
      base: "digits",
      ativacao: "relu",
      lr: "0.05",
      epocas: "10",
      batch_size: "64",
      test_size: "0.25",
      seed: "42",
      num_filtros: "6",
      kernel_size: "3",
      filtro_idx: "0",
    },
    iris_auditoria: {
      modelo: "perceptron",
      base: "iris",
      ativacao: "degrau",
      lr: "0.1",
      epocas: "30",
      batch_size: "1",
      test_size: "0.25",
      seed: "42",
      feat_x: "0",
      feat_y: "2",
      neuronio_idx: "0",
    },
  };

  const form = document.getElementById("form-treino");
  const elEpocas = document.getElementById("epocas");
  const elHintEpocas = document.getElementById("hint-epocas");
  const elLr = document.getElementById("lr");
  const elBatchSize = document.getElementById("batch_size");
  const elTestSize = document.getElementById("test_size");
  const elSeed = document.getElementById("seed");
  const elMetaDivisao = document.getElementById("meta-divisao");

  const elDescBase = document.getElementById("desc-base");
  const elAvisoBaseCnn = document.getElementById("aviso-base-cnn");
  const elBlocoCsv = document.getElementById("bloco-csv");
  const elCsvDropzone = document.getElementById("csv-dropzone");
  const elCsvFile = document.getElementById("csv_file");
  const elStatusCsv = document.getElementById("status-csv");
  const elBlocoZip = document.getElementById("bloco-zip");
  const elZipDropzone = document.getElementById("zip-dropzone");
  const elZipFile = document.getElementById("zip_file");
  const elStatusZip = document.getElementById("status-zip");
  const elZipCardMeta = document.getElementById("zip-card-meta");

  const elAjudaAtiv = document.getElementById("ajuda-ativacao");
  const elAvisoAtiv = document.getElementById("aviso-ativacao");
  const elAvisoAtivTexto = document.getElementById("aviso-ativacao-texto");

  const elBlocoPerceptron = document.getElementById("bloco-perceptron");
  const elBlocoMlp = document.getElementById("bloco-mlp");
  const elBlocoCnn = document.getElementById("bloco-cnn");

  const elFeatX = document.getElementById("feat_x");
  const elFeatY = document.getElementById("feat_y");
  const elNeuronioPerceptron = document.getElementById("neuronio_idx");
  const elNeuronioMlp = document.getElementById("neuronio_idx_mlp");
  const elNumCamadas = document.getElementById("num_camadas_ocultas");
  const elNeuroniosOcultos = document.getElementById("neuronios_ocultos");
  const elNumFiltros = document.getElementById("num_filtros");
  const elFiltroIdx = document.getElementById("filtro_idx");

  const elBtnTreinar = document.getElementById("btn-treinar");
  const elBtnTreinarTexto = document.getElementById("btn-treinar-texto");
  const elAvisoTreinando = document.getElementById("aviso-treinando");

  function getRadioValue(name) {
    const checked = form.querySelector(`input[name="${name}"]:checked`);
    return checked ? checked.value : "";
  }

  function setRadioValue(name, value) {
    const target = form.querySelector(`input[name="${name}"][value="${value}"]`);
    if (target) {
      target.checked = true;
    }
  }

  function syncCardSelection(selector, name) {
    const activeVal = getRadioValue(name);
    document.querySelectorAll(selector).forEach((el) => {
      const input = el.querySelector(`input[name="${name}"]`);
      el.classList.toggle("is-selected", Boolean(input && input.value === activeVal));
    });
  }

  function atualizarResumoDivisao() {
    if (!elMetaDivisao) return;
    const valNorm = String(elTestSize.value || "0.25").replace(",", ".");
    const pct = Math.round(parseFloat(valNorm) * 100);
    const seed = elSeed.value || "42";
    elMetaDivisao.textContent = `Teste ${isNaN(pct) ? 25 : pct}% · Seed ${seed}`;
  }

  function atualizarCompatibilidadeBase() {
    const modelo = getRadioValue("modelo");
    const base = getRadioValue("base");
    const meta = BASES_META[base] || {};
    const ehIncompativel = modelo === "cnn" && meta.tipo !== "imagem";

    document.querySelectorAll(".base-card").forEach((card) => {
      const tipo = card.dataset.baseTipo;
      card.classList.toggle("is-caution", modelo === "cnn" && tipo !== "imagem");
    });

    if (elAvisoBaseCnn) {
      elAvisoBaseCnn.style.display = ehIncompativel ? "flex" : "none";
    }
  }

  function atualizarEstadoAtivacoes(autoAjustarSeInvalida) {
    const modelo = getRadioValue("modelo");
    const permitidas = ATIVACOES_PERMITIDAS[modelo] || [];
    let atual = getRadioValue("ativacao");

    if (autoAjustarSeInvalida && !permitidas.includes(atual) && permitidas.length > 0) {
      atual = permitidas[0];
      setRadioValue("ativacao", atual);
    }

    syncCardSelection(".act-pill", "ativacao");

    document.querySelectorAll(".act-pill").forEach((pill) => {
      const chave = pill.dataset.ativacao;
      const permitida = permitidas.includes(chave);
      pill.classList.toggle("is-not-allowed", !permitida);
      pill.title = permitida
        ? `Recomendada / permitida para ${modelo.toUpperCase()}`
        : `Não permitida para ${modelo.toUpperCase()} (selecionável para testar validação RF12)`;
    });

    const nomesPermitidos = permitidas.map((a) => ROTULOS_ATIVACAO[a] || a).join(", ");
    elAjudaAtiv.textContent = `Permitidas para ${modelo.toUpperCase()}: ${nomesPermitidos}.`;

    const invalidaSelecionada = atual && !permitidas.includes(atual);
    if (invalidaSelecionada) {
      const rotulo = ROTULOS_ATIVACAO[atual] || atual;
      if (modelo === "mlp" && atual === "degrau") {
        elAvisoAtivTexto.textContent =
          "Degrau não é permitida no MLP (derivada nula impede backpropagation). Ao treinar, o servidor exibirá o tratamento de erro RF12.";
      } else {
        elAvisoAtivTexto.textContent =
          `${rotulo} não é permitida para ${modelo.toUpperCase()}. Você pode clicar em treinar para demonstrar a validação RF12.`;
      }
      elAvisoAtiv.style.display = "flex";
    } else {
      elAvisoAtiv.style.display = "none";
    }
  }

  function atualizarCamposModelo(autoAjustarAtivacao) {
    const modelo = getRadioValue("modelo");
    syncCardSelection(".model-card", "modelo");
    syncCardSelection(".seg-opt", "kernel_size");

    const maxEp = LIMITES_EPOCAS[modelo] || 200;
    elEpocas.max = String(maxEp);
    elHintEpocas.textContent = `máx. ${maxEp}`;
    if (parseInt(elEpocas.value || "0", 10) > maxEp) {
      elEpocas.value = modelo === "cnn" ? "15" : "50";
    }

    elBlocoPerceptron.style.display = modelo === "perceptron" ? "block" : "none";
    elBlocoMlp.style.display = modelo === "mlp" ? "block" : "none";
    elBlocoCnn.style.display = modelo === "cnn" ? "block" : "none";

    atualizarEstadoAtivacoes(autoAjustarAtivacao);
    atualizarCompatibilidadeBase();
  }

  function popularSelectAtributos(selectEl, nomes, indicePadrao, forcarValor) {
    const valorPreferido =
      forcarValor !== undefined
        ? String(forcarValor)
        : selectEl.dataset.valor || selectEl.value;

    selectEl.innerHTML = "";
    if (!nomes || nomes.length === 0) {
      const opt = document.createElement("option");
      opt.value = String(indicePadrao);
      opt.textContent = `Atributo ${indicePadrao + 1}`;
      selectEl.appendChild(opt);
      selectEl.value = String(indicePadrao);
      return;
    }

    nomes.forEach((nome, idx) => {
      const opt = document.createElement("option");
      opt.value = String(idx);
      opt.textContent = `${idx + 1}. ${nome}`;
      selectEl.appendChild(opt);
    });

    const idxAnt = parseInt(valorPreferido, 10);
    if (!isNaN(idxAnt) && idxAnt >= 0 && idxAnt < nomes.length) {
      selectEl.value = String(idxAnt);
    } else {
      selectEl.value = String(Math.min(indicePadrao, nomes.length - 1));
    }
    delete selectEl.dataset.valor;
  }

  function atualizarBase(featXOverride, featYOverride) {
    const base = getRadioValue("base");
    syncCardSelection(".base-card", "base");

    const meta = BASES_META[base] || {};
    elDescBase.textContent = meta.descricao || "";
    elBlocoCsv.style.display = base === "csv" ? "block" : "none";
    if (elBlocoZip) {
      elBlocoZip.style.display = base === "imagens_zip" ? "block" : "none";
    }

    const nomes = meta.feature_names || [];
    popularSelectAtributos(elFeatX, nomes, 0, featXOverride);
    popularSelectAtributos(elFeatY, nomes, nomes.length > 1 ? 1 : 0, featYOverride);

    atualizarCompatibilidadeBase();
  }

  function aplicarPreset(chave, autorun) {
    const preset = PRESETS[chave];
    if (!preset) return;

    setRadioValue("modelo", preset.modelo);
    setRadioValue("base", preset.base);
    setRadioValue("ativacao", preset.ativacao);

    if (preset.lr) elLr.value = preset.lr;
    if (preset.epocas) elEpocas.value = preset.epocas;
    if (preset.batch_size) elBatchSize.value = preset.batch_size;
    if (preset.test_size) elTestSize.value = preset.test_size;
    if (preset.seed) elSeed.value = preset.seed;

    if (preset.num_camadas_ocultas) elNumCamadas.value = preset.num_camadas_ocultas;
    if (preset.neuronios_ocultos) elNeuroniosOcultos.value = preset.neuronios_ocultos;
    if (preset.num_filtros) elNumFiltros.value = preset.num_filtros;
    if (preset.kernel_size) setRadioValue("kernel_size", preset.kernel_size);
    if (preset.filtro_idx) elFiltroIdx.value = preset.filtro_idx;
    if (preset.neuronio_idx !== undefined) {
      elNeuronioPerceptron.value = preset.neuronio_idx;
      elNeuronioMlp.value = preset.neuronio_idx;
    }

    atualizarCamposModelo(false);
    atualizarBase(preset.feat_x, preset.feat_y);
    atualizarResumoDivisao();

    document.querySelectorAll(".preset-chip").forEach((btn) => {
      btn.classList.toggle("is-applied", btn.dataset.preset === chave);
    });

    if (autorun) {
      if (typeof form.requestSubmit === "function") {
        form.requestSubmit();
      } else {
        form.submit();
      }
    } else {
      elBtnTreinar.focus({ preventScroll: false });
    }
  }

  // Event listeners for radios
  form.querySelectorAll('input[name="modelo"]').forEach((radio) => {
    radio.addEventListener("change", () => atualizarCamposModelo(true));
  });

  form.querySelectorAll('input[name="base"]').forEach((radio) => {
    radio.addEventListener("change", () => atualizarBase());
  });

  form.querySelectorAll('input[name="ativacao"]').forEach((radio) => {
    radio.addEventListener("change", () => atualizarEstadoAtivacoes(false));
  });

  form.querySelectorAll('input[name="kernel_size"]').forEach((radio) => {
    radio.addEventListener("change", () => syncCardSelection(".seg-opt", "kernel_size"));
  });

  elTestSize.addEventListener("input", atualizarResumoDivisao);
  elSeed.addEventListener("input", atualizarResumoDivisao);

  elNeuronioMlp.addEventListener("input", () => {
    elNeuronioPerceptron.value = elNeuronioMlp.value;
  });
  elNeuronioPerceptron.addEventListener("input", () => {
    elNeuronioMlp.value = elNeuronioPerceptron.value;
  });

  // Preset buttons (sidebar + quickstart cards)
  document.querySelectorAll("[data-preset]").forEach((btn) => {
    btn.addEventListener("click", () => {
      aplicarPreset(btn.dataset.preset, btn.dataset.autorun === "true");
    });
  });

  // CSV upload & drag-and-drop
  async function validarCsvSelecionado(file) {
    if (!file) return;
    elStatusCsv.className = "csv-status";
    elStatusCsv.textContent = `Lendo e validando "${file.name}"...`;

    const fd = new FormData();
    fd.append("csv_file", file);
    try {
      const resp = await fetch("/api/csv-colunas", { method: "POST", body: fd });
      const dados = await resp.json();
      if (!dados.ok) {
        elStatusCsv.className = "csv-status is-error";
        elStatusCsv.textContent = dados.erro;
        return;
      }
      BASES_META.csv.feature_names = dados.feature_names;
      elStatusCsv.className = "csv-status is-ready";
      elStatusCsv.innerHTML = `Carregado: <strong>${dados.nome_arquivo}</strong> (${dados.n_amostras} amostras, ${dados.feature_names.length} atributos, classes: ${dados.class_names.join(", ")}).`;

      const csvCardMeta = document.querySelector('.base-card input[value="csv"]')?.closest(".base-card")?.querySelector(".base-meta");
      if (csvCardMeta) {
        csvCardMeta.textContent = `Em cache: ${dados.nome_arquivo}`;
      }

      if (getRadioValue("base") === "csv") {
        atualizarBase();
      }
    } catch (_err) {
      elStatusCsv.className = "csv-status is-error";
      elStatusCsv.textContent = "Não foi possível validar o CSV automaticamente; tente treinar.";
    }
  }

  elCsvFile.addEventListener("change", () => {
    const file = elCsvFile.files && elCsvFile.files[0];
    if (file) validarCsvSelecionado(file);
  });

  if (elCsvDropzone) {
    ["dragenter", "dragover"].forEach((evName) => {
      elCsvDropzone.addEventListener(evName, (e) => {
        e.preventDefault();
        elCsvDropzone.classList.add("is-dragover");
      });
    });
    ["dragleave", "drop"].forEach((evName) => {
      elCsvDropzone.addEventListener(evName, (e) => {
        e.preventDefault();
        elCsvDropzone.classList.remove("is-dragover");
      });
    });
    elCsvDropzone.addEventListener("drop", (e) => {
      const files = e.dataTransfer && e.dataTransfer.files;
      if (files && files.length > 0) {
        try {
          const dt = new DataTransfer();
          dt.items.add(files[0]);
          elCsvFile.files = dt.files;
        } catch (_e) {
          // Fallback: API already caches the uploaded CSV on the server
        }
        validarCsvSelecionado(files[0]);
      }
    });
  }

  // ZIP images upload & drag-and-drop
  async function validarZipSelecionado(file) {
    if (!file || !elStatusZip) return;
    elStatusZip.className = "csv-status";
    elStatusZip.textContent = `Lendo e validando "${file.name}"...`;

    const fd = new FormData();
    fd.append("zip_file", file);
    try {
      const resp = await fetch("/api/imagens-info", { method: "POST", body: fd });
      const ct = resp.headers.get("content-type") || "";
      if (!ct.includes("application/json")) {
        elStatusZip.className = "csv-status is-error";
        elStatusZip.textContent =
          resp.status === 413
            ? "O arquivo ZIP ultrapassa o limite maximo de 256 MB."
            : `Erro HTTP ${resp.status} ao validar o ZIP.`;
        return;
      }
      const dados = await resp.json();
      if (!dados.ok) {
        elStatusZip.className = "csv-status is-error";
        elStatusZip.textContent = dados.erro;
        return;
      }
      if (BASES_META.imagens_zip) {
        BASES_META.imagens_zip.feature_names = dados.feature_names;
      }
      elStatusZip.className = "csv-status is-ready";
      elStatusZip.innerHTML = `Carregado: <strong>${dados.nome_arquivo}</strong> (${dados.n_amostras} imagens ${dados.altura}×${dados.largura}, classes: ${dados.class_names.join(", ")}).`;

      if (elZipCardMeta) {
        elZipCardMeta.textContent = `Em cache: ${dados.nome_arquivo} (${dados.n_amostras} imgs)`;
      }
      if (getRadioValue("base") === "imagens_zip") {
        atualizarBase();
      }
    } catch (_err) {
      elStatusZip.className = "csv-status is-error";
      elStatusZip.textContent = "Não foi possível validar o ZIP automaticamente; tente treinar.";
    }
  }

  if (elZipFile) {
    elZipFile.addEventListener("change", () => {
      const file = elZipFile.files && elZipFile.files[0];
      if (file) validarZipSelecionado(file);
    });
  }

  if (elZipDropzone) {
    ["dragenter", "dragover"].forEach((evName) => {
      elZipDropzone.addEventListener(evName, (e) => {
        e.preventDefault();
        elZipDropzone.classList.add("is-dragover");
      });
    });
    ["dragleave", "drop"].forEach((evName) => {
      elZipDropzone.addEventListener(evName, (e) => {
        e.preventDefault();
        elZipDropzone.classList.remove("is-dragover");
      });
    });
    elZipDropzone.addEventListener("drop", (e) => {
      const files = e.dataTransfer && e.dataTransfer.files;
      if (files && files.length > 0 && elZipFile) {
        try {
          const dt = new DataTransfer();
          dt.items.add(files[0]);
          elZipFile.files = dt.files;
        } catch (_e) {
          // Fallback: API already caches the uploaded ZIP on the server
        }
        validarZipSelecionado(files[0]);
      }
    });
  }

  // Interactive inference (Testar Nova Amostra)
  const formPrever = document.getElementById("form-prever");
  if (formPrever) {
    const elLinhaCsv = document.getElementById("pred-linha-csv");
    const btnPreencherCsv = document.getElementById("btn-preencher-csv");
    const btnPreencherMedias = document.getElementById("btn-preencher-medias");
    const elPredImgFile = document.getElementById("pred-img-file");
    const elPredImgNome = document.getElementById("pred-img-nome");
    const btnPrever = document.getElementById("btn-prever");
    const elPredErro = document.getElementById("pred-erro");
    const elPredErroTexto = document.getElementById("pred-erro-texto");
    const elPredResultado = document.getElementById("pred-resultado");
    const elPredClasse = document.getElementById("pred-classe-prevista");
    const elPredPreviewBox = document.getElementById("pred-preview-box");
    const elPredPreviewImg = document.getElementById("pred-preview-img");
    const elPredProbs = document.getElementById("pred-probs-list");
    const camposAtrib = Array.from(formPrever.querySelectorAll(".pred-feat-input"));

    function mostrarErroPredicao(msg) {
      elPredErroTexto.textContent = msg;
      elPredErro.style.display = "flex";
      elPredResultado.style.display = "none";
    }

    if (btnPreencherMedias) {
      btnPreencherMedias.addEventListener("click", () => {
        camposAtrib.forEach((inp) => {
          inp.value = inp.placeholder;
        });
        if (elLinhaCsv) elLinhaCsv.value = "";
      });
    }

    if (btnPreencherCsv && elLinhaCsv) {
      btnPreencherCsv.addEventListener("click", () => {
        const bruto = elLinhaCsv.value.trim();
        if (!bruto) {
          mostrarErroPredicao("Cole uma linha com os valores antes de preencher os campos.");
          return;
        }
        let partes;
        if (bruto.includes(";")) {
          partes = bruto.split(";").map((s) => s.trim().replace(",", ".")).filter(Boolean);
        } else if (bruto.includes(",")) {
          partes = bruto.split(",").map((s) => s.trim()).filter(Boolean);
        } else {
          partes = bruto.split(/\s+/).map((s) => s.trim().replace(",", ".")).filter(Boolean);
        }
        if (partes.length !== camposAtrib.length) {
          mostrarErroPredicao(`A linha tem ${partes.length} valores, mas o modelo espera ${camposAtrib.length} atributos.`);
          return;
        }
        elPredErro.style.display = "none";
        camposAtrib.forEach((inp, idx) => {
          inp.value = partes[idx];
        });
      });
    }

    if (elPredImgFile && elPredImgNome) {
      elPredImgFile.addEventListener("change", () => {
        const file = elPredImgFile.files && elPredImgFile.files[0];
        if (file) {
          elPredImgNome.textContent = `Selecionada: ${file.name}`;
        }
      });
    }

    formPrever.addEventListener("submit", async (e) => {
      e.preventDefault();
      elPredErro.style.display = "none";
      const textoOriginal = btnPrever.textContent;
      btnPrever.disabled = true;
      btnPrever.textContent = "Prevendo...";

      try {
        let resp;
        const imgFile = elPredImgFile && elPredImgFile.files && elPredImgFile.files[0];
        if (imgFile) {
          const fd = new FormData();
          fd.append("imagem_file", imgFile);
          resp = await fetch("/api/prever", { method: "POST", body: fd });
        } else if (camposAtrib.length > 0) {
          const valores = camposAtrib.map((inp) => inp.value);
          resp = await fetch("/api/prever", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ valores }),
          });
        } else {
          const linha = elLinhaCsv ? elLinhaCsv.value : "";
          resp = await fetch("/api/prever", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ linha_csv: linha }),
          });
        }

        const dados = await resp.json();
        if (!dados.ok) {
          mostrarErroPredicao(dados.erro || "Não foi possível realizar a predição.");
          return;
        }

        elPredClasse.textContent = dados.classe_prevista;
        if (dados.preview_img && elPredPreviewBox && elPredPreviewImg) {
          elPredPreviewImg.src = dados.preview_img;
          elPredPreviewBox.style.display = "flex";
        } else if (elPredPreviewBox) {
          elPredPreviewBox.style.display = "none";
        }

        elPredProbs.innerHTML = "";
        const topProbs = (dados.probabilidades || []).slice(0, 6);
        topProbs.forEach((item, idx) => {
          const pct = Math.max(0, Math.min(100, item.prob * 100));
          const row = document.createElement("div");
          row.className = "prob-row" + (idx === 0 ? " is-top" : "");
          row.innerHTML = `
            <span class="prob-label">${item.classe}</span>
            <div class="prob-bar-track"><div class="prob-bar-fill" style="width:${pct.toFixed(1)}%"></div></div>
            <span class="prob-pct">${pct.toFixed(1)}%</span>
          `;
          elPredProbs.appendChild(row);
        });

        elPredResultado.style.display = "block";
      } catch (_err) {
        mostrarErroPredicao("Erro de comunicação com o servidor ao prever amostra.");
      } finally {
        btnPrever.disabled = false;
        btnPrever.textContent = textoOriginal;
      }
    });
  }

  // Form submit loading state
  form.addEventListener("submit", () => {
    if (getRadioValue("modelo") === "mlp") {
      elNeuronioPerceptron.value = elNeuronioMlp.value;
    }
    elAvisoTreinando.style.display = "flex";
    elBtnTreinar.disabled = true;
    if (elBtnTreinarTexto) {
      elBtnTreinarTexto.textContent = "Treinando...";
    }
  });

  // Navigation active state & mobile toggle
  const navPrincipal = document.getElementById("nav-principal");
  const btnMenuMobile = document.getElementById("btn-menu-mobile");
  const navLinks = document.querySelectorAll(".nav-link");

  if (btnMenuMobile && navPrincipal) {
    btnMenuMobile.addEventListener("click", () => {
      const aberto = navPrincipal.classList.toggle("is-open");
      btnMenuMobile.setAttribute("aria-expanded", String(aberto));
    });
  }

  navLinks.forEach((link) => {
    link.addEventListener("click", (e) => {
      const targetId = link.dataset.section;
      const targetEl = targetId ? document.getElementById(targetId) : null;
      if (!targetEl) {
        e.preventDefault();
        const fallback = document.getElementById("sec-resultados");
        if (fallback) fallback.scrollIntoView({ behavior: "smooth" });
      }
      navLinks.forEach((l) => l.classList.remove("is-active"));
      link.classList.add("is-active");
      if (navPrincipal && navPrincipal.classList.contains("is-open")) {
        navPrincipal.classList.remove("is-open");
        if (btnMenuMobile) btnMenuMobile.setAttribute("aria-expanded", "false");
      }
    });
  });

  // Quick Guide modal
  const modalGuia = document.getElementById("modal-guia");
  const btnAbrirGuia = document.getElementById("btn-abrir-guia");
  const btnGuiaInline = document.getElementById("btn-guia-inline");
  const btnFecharGuia = document.getElementById("btn-fechar-guia");

  function abrirModal(modalEl) {
    if (!modalEl) return;
    modalEl.hidden = false;
    document.body.style.overflow = "hidden";
  }

  function fecharModal(modalEl) {
    if (!modalEl) return;
    modalEl.hidden = true;
    document.body.style.overflow = "";
  }

  if (btnAbrirGuia) btnAbrirGuia.addEventListener("click", () => abrirModal(modalGuia));
  if (btnGuiaInline) btnGuiaInline.addEventListener("click", () => abrirModal(modalGuia));
  if (btnFecharGuia) btnFecharGuia.addEventListener("click", () => fecharModal(modalGuia));

  if (modalGuia) {
    modalGuia.addEventListener("click", (e) => {
      if (e.target === modalGuia) fecharModal(modalGuia);
    });

    const tabs = modalGuia.querySelectorAll(".modal-tab");
    const panels = modalGuia.querySelectorAll(".tab-panel");
    tabs.forEach((tab) => {
      tab.addEventListener("click", () => {
        const alvo = tab.dataset.tab;
        tabs.forEach((t) => {
          const ativo = t === tab;
          t.classList.toggle("is-active", ativo);
          t.setAttribute("aria-selected", String(ativo));
        });
        panels.forEach((p) => {
          const ativo = p.id === alvo;
          p.hidden = !ativo;
          p.classList.toggle("is-active", ativo);
        });
      });
    });
  }

  // Chart zoom lightbox
  const modalLightbox = document.getElementById("modal-lightbox");
  const lightboxImg = document.getElementById("lightbox-img");
  const lightboxTitulo = document.getElementById("lightbox-titulo");
  const btnFecharLightbox = document.getElementById("btn-fechar-lightbox");

  document.querySelectorAll(".chart-img").forEach((img) => {
    img.addEventListener("click", () => {
      if (!modalLightbox || !lightboxImg) return;
      lightboxImg.src = img.src;
      lightboxImg.alt = img.alt;
      if (lightboxTitulo) {
        lightboxTitulo.textContent = img.dataset.zoomTitle || img.alt || "Visualização do gráfico";
      }
      abrirModal(modalLightbox);
    });
  });

  if (btnFecharLightbox) btnFecharLightbox.addEventListener("click", () => fecharModal(modalLightbox));
  if (modalLightbox) {
    modalLightbox.addEventListener("click", (e) => {
      if (e.target === modalLightbox) fecharModal(modalLightbox);
    });
  }

  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      if (modalGuia && !modalGuia.hidden) fecharModal(modalGuia);
      if (modalLightbox && !modalLightbox.hidden) fecharModal(modalLightbox);
    }
  });

  const btnLimparHistorico = document.getElementById("btn-limpar-historico");
  if (btnLimparHistorico) {
    btnLimparHistorico.addEventListener("click", async () => {
      const modelo = btnLimparHistorico.dataset.modelo || "";
      const baseNome = btnLimparHistorico.dataset.base || "";
      btnLimparHistorico.disabled = true;
      try {
        const resp = await fetch("/api/historico/limpar", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ modelo, base_nome: baseNome }),
        });
        if (resp.ok) {
          const secHistorico = document.getElementById("sec-historico");
          if (secHistorico) secHistorico.remove();
        }
      } finally {
        btnLimparHistorico.disabled = false;
      }
    });
  }

  // Initial hydration (do NOT force-override server-rendered activation)
  atualizarCamposModelo(false);
  atualizarBase();
  atualizarResumoDivisao();
})();
