# Rassegna della letteratura per Agamemnon: MoE enormi su una singola macchina (stato dell'arte a dicembre 2026)

Data: 2026-12-17. Obiettivo: servire Inkling (~975B totali, ~41B attivi, 66 layer, 256 expert routed top-6 + 2 shared, ~1M di contesto) su una workstation con molta RAM e SSD, con al più una GPU piccola.

---

## 0. Metodo e legenda

- **Fonti**: abstract arXiv scaricati con l'API ufficiale `export.arxiv.org` (111 voci lette per intero, campo *comment* per la venue). README dei repo, blog e paper letti alla fonte. Il paper SOSP'25 di KTransformers è stato estratto dal PDF con `pdftotext`.
- **VERIFICATO**: ho aperto la fonte primaria (abstract, README, blog o PDF) e il numero riportato compare lì. *Attenzione*: per quasi tutti i paper ho letto **solo l'abstract**, non la sezione sperimentale. I numeri sono quindi quelli dichiarati dagli autori, spesso senza l'hardware esatto. Se l'abstract non indica l'hardware, lo scrivo.
- **DA VERIFICARE**: visto solo in uno snippet di ricerca, in una fonte secondaria o ricordato, senza riscontro sulla fonte primaria.
- **⚠ recente**: preprint di luglio-dicembre 2026 (ID arXiv 2607-2612), di cui sono stati verificati solo l'esistenza e l'abstract. Ricezione e riproducibilità non sono ancora valutabili. Diversi citano modelli recenti (Qwen3.5/3.6/3.8, DeepSeek-V4/V4.1-Flash, GLM-5.x, Inkling-2-Mini/Small, Kimi K3): li riporto come li scrivono gli autori.
- Nessun numero è inventato. Dove manca, scrivo "non riportato nell'abstract".

---

## 1. Numeri di riferimento per Inkling su Agamemnon (stime mie, da `config.json` e documenti del repo)

Servono a capire quali leve contano davvero. Sono **mie stime aritmetiche**, non misure.

| Grandezza | Valore stimato |
|---|---|
| Parametri per expert routed (w13 2·3072·6144 + w2 6144·3072) | 56,6 M |
| Byte per expert: BF16 / int4 g128 (scale+zero fp32 → ~4,5 bpw) / int2 | ~113 MB / ~30-32 MB / ~15-16 MB |
| Expert routed totali (64 layer MoE × 256) | 16.384 → int4 ≈ 0,5 TB, int2 ≈ 0,25 TB (colibri riporta 514 GB scaricati per Inkling int4, coerente) |
| Expert routed letti per token (64 × 6) | 384 → ~11,5-12 GB/token in int4, ~6 GB in int2 |
| Se il set è residente in RAM (~80 GB/s desktop, ~300+ GB/s server 8-12 canali) | limite di banda ~6-7 tok/s (desktop, int4) prima dell'attenzione |
| Se il 40% dei byte arriva da NVMe (~7 GB/s) | ~4,6 GB da SSD/token → ~0,65 s/token → ≤1,5 tok/s |
| KV dei layer globali (11 × 8 head KV × 128 × K,V × BF16) | **45 KB/token → ~47 GB a 1M token** |
| KV dei layer sliding (55 × 16 × 128 × 2 × 2 B × 512) | ~230 MB, costante |

Conseguenze:
1. Quando il working set sfora la RAM, il decode è **I/O-bound** e la leva è il numero di byte letti da SSD per token: hit rate, byte per expert, expert per token, ammortamento su più token.
2. Quando il set è residente, il decode è **limitato dalla banda DRAM**: conta la qualità del kernel rispetto a STREAM.
3. Oltre ~100-200K token, **il KV dei soli 11 layer globali pesa per token quanto o più degli expert** (47 GB a 1M contro ~12 GB di expert int4). Per contesti lunghi il collo di bottiglia si sposta sull'attenzione globale.

Un riferimento esterno diretto: il README di **colibri** (engine C per MoE da SSD, citato anche in `MODEL_FORMAT.md` per il reader safetensors "st.h") riporta **Inkling 975B int4: 0,25 tok/s su Ryzen 9 7900, 187 GB di RAM, RTX A6000**. Fonte: https://github.com/JustVugg/colibri. VERIFICATO, è il README; condizioni di misura non dettagliate.

---

## 2. Area 1: offloading e streaming degli expert, predizione e prefetch, caching, esecuzione ibrida CPU-GPU

### 2.1 Lavori fondativi (2023-2025)

- **Fast Inference of MoE Language Models with Offloading.** Eliseev, Mazur. Technical report, 2023. https://arxiv.org/abs/2312.17238
  Idea: cache LRU degli expert più "speculative expert loading", cioè applicare il gate del layer successivo all'hidden state corrente per caricare in anticipo, con quantizzazione mista. Risultato nell'abstract: solo qualitativo (Mixtral-8x7B su desktop e Colab gratuito). VERIFICATO (abstract). Il meccanismo di gate-lookahead lo conosco dal paper ed è DA VERIFICARE nel testo.
- **Pre-gated MoE.** Hwang et al. (KAIST/Microsoft). arXiv 2308.12066; venue ISCA 2024 DA VERIFICARE. https://arxiv.org/abs/2308.12066
  Idea: addestrare un gate che sceglie gli expert del layer successivo (co-design algoritmo-sistema). Risultato: abstract qualitativo ("single GPU"). VERIFICATO (abstract). Richiede training, quindi poco adatto ad Agamemnon.
- **MoE-Infinity.** Xue et al. (Edinburgh). arXiv 2401.14361. https://arxiv.org/abs/2401.14361
  Idea: a batch 1 il riuso degli expert è alto; tracce di attivazione a livello di richiesta guidano rimpiazzo e prefetch. Risultato: latenza per token migliore di 3,1-16,7× rispetto a vLLM, Ollama, DeepSpeed e BrainStorm (DeepSeek, Mixtral). VERIFICATO (abstract; hardware non indicato).
- **Fiddler.** Kamahori et al. (UW). ICLR 2025. https://arxiv.org/abs/2402.07033
  Idea: per un expert mancante sulla GPU conviene spesso **calcolarlo sulla CPU** invece di trasferirne i pesi. Risultato: 1,26× a batch singolo, 1,30× su prefill lunghi, 11,57× in beam search. VERIFICATO (abstract).
- **MoE-Lightning.** Cao et al. (Berkeley). arXiv 2411.11217; venue ASPLOS 2025 DA VERIFICARE. https://arxiv.org/abs/2411.11217
  Idea: pipeline CPU-GPU-I/O (CGOPipe) con pesi paginati e un roofline gerarchico (HRM) per scegliere la policy. Orientato al throughput batch. Risultato: fino a 10,3× il throughput su Mixtral 8x7B con una T4 da 16 GB. VERIFICATO (abstract).
- **HOBBIT.** Tang et al. arXiv 2411.01433. https://arxiv.org/abs/2411.01433
  Idea: sostituire gli **expert meno critici che mancano in cache con versioni a precisione più bassa** (caricamento più rapido), con prefetch a livello di layer e cache multidimensionale. Costruito su llama.cpp. Risultato: fino a 9,93× in decode rispetto ai sistemi di offloading SOTA, su dispositivi edge. VERIFICATO (abstract).
- **ProMoE.** Song et al. (SJTU IPADS). arXiv 2410.22134. https://arxiv.org/abs/2410.22134
  Idea: predittore appreso sui risultati intermedi per un caching proattivo. Risultato: 2,20× in media (max 3,21×) in prefill e 2,07× (max 5,02×) in decode. VERIFICATO (abstract).
- **AdapMoE.** Zhong et al. (PKU). arXiv 2408.10284; venue ICCAD 2024 DA VERIFICARE. https://arxiv.org/abs/2408.10284
  Idea: gating adattivo basato sulla sensibilità (numero variabile di expert) più prefetch e gestione della cache. Risultato: −25% di expert attivati, 1,35× senza perdita di accuratezza. VERIFICATO (abstract).
- **HybriMoE.** Zhong et al. (PKU). DAC 2025. https://arxiv.org/abs/2504.05897
  Idea: scheduling dinamico intra-layer CPU/GPU, prefetch inter-layer guidato dall'impatto, caching a punteggio. Costruito su KTransformers. Risultato: 1,33× in prefill e 1,70× in decode rispetto a KTransformers. VERIFICATO (abstract).
- **ExpertFlow.** He et al. DAC'26 (dal campo *comment*). https://arxiv.org/abs/2410.17954
  Idea: un predittore transformer stima il routing di **tutti** i layer in un solo passo, raggruppa i token con route simili e corregge le mispredizioni a runtime. Risultato: fino a −93,72% di memoria GPU e fino a 10× il throughput. VERIFICATO (abstract).
- **DAOP.** Zhang, Aggarwal, Mitra (NUS). DATE 2025. https://arxiv.org/abs/2501.10375
  Idea: allocazione CPU/GPU per sequenza e **pre-calcolo sulla CPU** degli expert predetti, con "graceful degradation". Risultato: fino a 8,20× rispetto a caching+prefetch e 1,35× rispetto all'offloading. VERIFICATO (abstract).
- **Fate.** Fang et al. arXiv 2502.12224. https://arxiv.org/abs/2502.12224
  Idea: **l'input del gate dei layer adiacenti basta per prefetchare** con alta accuratezza; caching "shallow-favoring" con hit rate fino al 99%; quantizzazione dedicata. Risultato: fino a 4,1× e 2,2× in decode rispetto a load-on-demand e ai metodi basati su activation path. VERIFICATO (abstract).
- **ExFlow.** Yao et al. arXiv 2401.08383. https://arxiv.org/abs/2401.08383
  Idea: forte **affinità inter-layer** tra expert (probabilità condizionate tra layer); setting distribuito. Risultato: fino al −67% di latenza di routing cross-GPU e 2,2× di throughput. VERIFICATO (abstract). È utile come evidenza che il routing del layer L+1 è prevedibile da quello del layer L.
- **FineMoE.** Yu et al. arXiv 2502.05370. https://arxiv.org/abs/2502.05370
  Idea: pattern fini di selezione più hint semantici dal prompt per prefetch, caching e offloading. Risultato: −47% di latenza, +39% di hit rate (6 GPU). VERIFICATO (abstract).
- **Mixture of Cache-Conditional Experts (Cache-Prior).** Skliar et al. (Qualcomm). TMLR 06/2025. https://arxiv.org/abs/2412.00099
  Idea: **routing cache-aware** che spinge il router verso expert già in DRAM, senza training. Risultato: 2× su dispositivi mobili. VERIFICATO (abstract).
- **LLM in a flash.** Alizadeh et al. (Apple). ACL 2024. https://arxiv.org/abs/2312.11514
  Idea: modello di costo per la flash: windowing (riuso dei neuroni recenti) e row-column bundling (letture contigue più grandi). Risultato: modelli fino a 2× la DRAM, 4-5× (CPU) e 20-25× (GPU) rispetto al caricamento naïf. VERIFICATO (abstract).
- **PowerInfer.** Song et al. (SJTU). SOSP 2024. https://arxiv.org/abs/2312.12456
  Idea: neuroni hot sulla GPU, cold sulla CPU (power-law). Risultato: fino a 11,69× rispetto a llama.cpp su RTX 4090; OPT-30B all'82% di un A100. VERIFICATO (abstract). È a grana di neurone, su modelli ReLU-sparsi: poco applicabile a Inkling (SwiGLU).
- **PowerInfer-2.** Xue et al. arXiv 2406.06282. https://arxiv.org/abs/2406.06282
  Idea: cluster di neuroni, pipeline I/O-calcolo, cache di neuroni segmentata, su smartphone. Risultato: modello da 47B a 11,68 tok/s su smartphone, fino a 27,8×. VERIFICATO (abstract).
- **KTransformers.** Chen et al. (Tsinghua MADSys + Approaching.AI). SOSP 2025. https://dl.acm.org/doi/10.1145/3731569.3764843, PDF: https://madsys.cs.tsinghua.edu.cn/publication/ktransformers-unleashing-the-full-potential-of-cpu/gpu-hybrid-inference-for-moe-models/SOSP25-chen.pdf
  Idea: expert routed sulla CPU con kernel AMX/AVX-512 (int4/int8), attenzione, KV e shared expert sulla GPU, scheduling asincrono. A questo si aggiunge **Expert Deferral**: una parte degli expert di un layer viene "differita" e il loro output entra nel residuo più tardi, così CPU e GPU si sovrappongono. Risultato (dal PDF): prefill 4,62-19,74× e decode 1,25-4,09× rispetto ai sistemi esistenti. Expert Deferral aggiunge fino a 1,45× di throughput con un calo medio di accuratezza ≤0,5%. Utilizzo CPU da meno del 75% a quasi il 100%. Configurazione scelta: 5 expert immediati e 3 differiti (DeepSeek-V3). Hardware: Xeon dual socket più A100 e RTX 4080. VERIFICATO (PDF).

### 2.2 2025-2026: SSD, predizione appresa, eviction (quasi tutto ⚠ recente)

- **SSD-LLaMA.** Liang et al. arXiv 2609.18110 (09/2026). https://arxiv.org/abs/2609.18110
  Idea: sistema nativo SSD→RAM→VRAM con pipeline I/O dedicata agli expert ed esecuzione ibrida; esegue **tutti** gli expert selezionati, senza pruning né sostituzione. Risultato: decode 2,10-15,58× e prefill 1,52-4,19× rispetto alle baseline; **>1 tok/s su un modello da un trilione di parametri con una RTX 5090 e ≤32 GB di RAM**. VERIFICATO (abstract). ⚠
- **APRO-MoE.** Xiong et al. arXiv 2612.16084 (10/12/2026). https://arxiv.org/abs/2612.16084
  Idea: **rappresentazione annidata dei pesi**: per ogni expert resta in memoria una base eseguibile a bassa precisione e dall'SSD si leggono solo i "raffinamenti" di precisione, per gli expert scelti in base al peso di gating accumulato. Kernel CPU e GPU lavorano direttamente sul formato annidato. Risultato: decode a richiesta singola 2,1-2,6× e prefill 10,0-20,9× rispetto alla baseline SSD più veloce, su Qwen3.5-122B-A10B e 397B-A17B; MMLU e HellaSwag entro 0,3 pp dall'alta precisione uniforme. VERIFICATO (abstract). ⚠ È il lavoro più vicino al problema di Agamemnon.
- **The Other Half of the Memory Wall (Edge0).** Lin et al. arXiv 2609.18063. https://arxiv.org/abs/2609.18063
  Idea: un "prerouter" per layer predice il routing del layer successivo **un token avanti**, e la predizione **diventa il routing** (staged = routed, niente miss); una LoRA di recupero compensa int4 e sostituzione del routing. Risultato: MoE da 35B a 20 tok/s in 3 GiB di memoria attiva su una macchina da 24 GB, "a pochi punti" dal teacher fp16. VERIFICATO (abstract). ⚠ Richiede training.
- **SeqMoE.** Wang et al. arXiv 2609.12978. https://arxiv.org/abs/2609.12978
  Idea: predizione del routing come **sequence modeling** (multi-step, multi-layer), prefetch formulato come job sequencing con deadline, **eviction Belady probabilistica**. Risultato: con il 45% degli expert residenti, 96,97% di hit rate e l'80,22% delle prestazioni a pesi interamente caricati. VERIFICATO (abstract). ⚠
- **Fewer Expert Transfers Without Changing Routing.** Bacon, Calanzone, Larouche. Workshop AXIOM @ NeurIPS 2026. https://arxiv.org/abs/2611.15842
  Idea: misurano i trasferimenti reali. Le policy che "congelano" il set di expert peggiorano la loss di almeno 0,067 nat. **L'eviction Belady (togliere l'expert il cui prossimo uso è più lontano) copia 2,1× meno expert di LRU senza perdita di qualità**, entro il 3,5% dell'ottimo. Conoscere la domanda dei prossimi 16 token recupera il 96% del guadagno; contare le richieste passate solo il 27%. OLMoE-1B-7B, L40S. VERIFICATO (abstract). ⚠ Un solo modello piccolo.
- **SpecMD.** Hoang et al. (Apple). arXiv 2602.03921. https://arxiv.org/abs/2602.03921
  Idea: framework di benchmark per le policy di cache MoE. L'accesso agli expert **non rispetta la località temporale assunta da LRU/LFU**. Propongono "Least-Stale". Risultato: fino a 85× meno collision miss di LRU; >88% di hit rate con il 5% (0,6 GB) di VRAM su OLMoE. Secondo uno snippet, la sostituzione con expert simili fallisce in tutte le configurazioni (DA VERIFICARE nel testo). VERIFICATO (abstract). ⚠
- **FlashMoE.** Kim et al. (KAIST). arXiv 2601.17063. https://arxiv.org/abs/2601.17063
  Idea: offload su SSD con una policy di cache **appresa** (ML leggero) che combina recency e frequency. Risultato: hit rate fino a +51% rispetto a LRU/LFU, fino a 2,6×. VERIFICATO (abstract). ⚠
- **Speculating Experts Accelerates Inference for MoE.** Madan et al. (UMD). arXiv 2603.19289. https://arxiv.org/abs/2603.19289
  Idea: usare le rappresentazioni interne correnti per speculare gli expert futuri e **eseguire gli expert speculati** senza ricaricare quelli veri; stimatori leggeri dove l'accuratezza cala. Risultato: fino al −14% di TPOT rispetto all'on-demand da RAM CPU. VERIFICATO (abstract). ⚠
- **Prefetch-Steered Routing (PSR).** S. Huang. arXiv 2610.34721. https://arxiv.org/abs/2610.34721
  Idea: il routing cache-aware più il prefetch asincrono rende l'output **dipendente dal timing dell'I/O**. PSR condiziona il routing su una **cache logica deterministica** (al più n expert predetti dal router successivo inseriti per layer e token); le copie fisiche incidono solo sulla latenza. Risultato: 2,2-2,3× più veloce di routing esatto più LRU su OLMoE (RTX 4090, 50%/25% di residenza), 25-30% più veloce di Cache-Prior, con differenze di benchmark di +0,1/+0,5 punti. VERIFICATO (abstract). ⚠
- **SMoE (expert substitution).** Zhu et al. arXiv 2508.18983. https://arxiv.org/abs/2508.18983
  Idea: sostituire gli expert attivati a bassa importanza con expert simili già in cache. Risultato: −48% di latenza di decode, hit >60%, "quasi lossless". VERIFICATO (abstract). Da leggere insieme a SpecMD, che riporta risultati contrari.
- **MoE-CORE.** Yang et al. arXiv 2610.01950. https://arxiv.org/abs/2610.01950
  Idea: capacità di cache non uniforme per layer, inizializzazione per dominio, rimpiazzo basato sulla storia del routing, prefetch cross-layer; sostituzione opzionale per i miss a basso punteggio, più MTP. Risultato: TPOT 38-45 ms contro ~1269 ms di vLLM Prefetch su DeepSeek-V4-Flash W4A8 (NPU). VERIFICATO (abstract). ⚠
- **SliceMoE.** Choi et al. (KAIST). DAC 2026. https://arxiv.org/abs/2512.12990
  Idea: **caching a bit-slice** (quantizzazione "Matryoshka" asimmetrica senza calibrazione, in cui la versione low-bit è un troncamento di quella high-bit) più warmup predittivo della cache durante il prefill. Risultato: decode fino a 1,81× (DeepSeek-V2-Lite) e 1,64× (Qwen1.5-MoE), energia fino a −2,85×. VERIFICATO (abstract).
- **PreMoE.** Pei et al. COLM 2026. https://arxiv.org/abs/2505.17639
  Idea: compilare varianti MoE sparse per dominio scegliendo gli expert con la Predicted Expert Utility calcolata dai logit del router. Risultato: fino al 50% di sparsità "quasi senza perdita", da 30B a 718B. VERIFICATO (abstract).
- **Ostinato.** Zhu, Guo. arXiv 2611.11533. https://arxiv.org/abs/2611.11533
  Idea: un pool GPU statico cross-layer; route residenti calcolate sulla GPU e route fredde sparse sulla CPU, senza copiare pesi nei turni brevi; pensato per agenti locali. Risultato: attesa dei tool-turn 2,5-6,6× più breve, sessioni 1,36-3,83× più rapide, 1,81-2,19× rispetto alla cache expert di llama.cpp su DeepSeek-V4.1-Flash da 335 GB. VERIFICATO (abstract). ⚠
- **Apex (adaptive expert assignment).** Lv et al. arXiv 2610.23006. https://arxiv.org/abs/2610.23006
  Idea: gli expert con molti token si trasferiscono alla GPU, quelli con pochi si calcolano sulla CPU, bilanciando i due percorsi. Risultato: prefill fino a +51,9%, decode fino a +39,5%. VERIFICATO (abstract). ⚠
- **HeteroMoE.** Xu et al. arXiv 2611.40668. https://arxiv.org/abs/2611.40668
  Idea: partizione CPU/GPU per singola chiamata MoE con un roofline che modella la chiamata CPU fusa come memory- o compute-bound. Risultato: 1,45-4,40× (DeepSeek-R1) e 1,51-3,70× (Kimi-K2) su H100; 1,16-3,86× su A6000. VERIFICATO (abstract). ⚠
- **Achieving Cloud-Grade SLOs for Local MoE.** Wang et al. (Tsinghua). OSDI '26. https://arxiv.org/abs/2606.10493
  Idea: stream-loading prefill, disaggregazione prefill/decode intra-nodo, kernel GEMV FP8 per AVX-512, parallelismo CPU fine. Risultato: **28 tok/s su DeepSeek-V3 INT4 e 21,5 tok/s su FP8 intatto**; prefill 1.200 tok/s; CPU dual socket con GPU consumer. VERIFICATO (abstract). ⚠ Secondo lo snippet il kernel raggiunge 815 GB/s su dual socket (DA VERIFICARE).
- **Expert Tiering on Unified Memory.** Nishiuchi, Ohta. arXiv 2612.15161. https://arxiv.org/abs/2612.15161
  Idea: tier di expert a copia singola su DGX Spark (128 GB unificati); letture SSD non bufferizzate verso slot host registrati; predizione del routing del layer successivo per partire un layer prima. Risultato: modello da 188 GB a 8 bit con il 60% di expert residenti: **17,6 tok/s senza draft e 30,0 tok/s con draft MTP**; llama.cpp tutto su CPU 5,2 e 8,8 tok/s con MTP. Output identico tra configurazioni. VERIFICATO (abstract). ⚠
- **Flash-MoE (repo).** Dan Woods, 03/2026. https://github.com/danveloper/flash-moe
  Idea: engine C/Metal che esegue Qwen3.5-397B-A17B leggendo gli expert dall'SSD con `pread()` parallelo e la page cache dell'OS ("trust the OS"), usando K=4 expert per token. Risultato: **4,36 tok/s a 4 bit e 5,74 tok/s a 2 bit** su MacBook Pro M3 Max con 48 GB e SSD da 17,5 GB/s. **Risultati negativi** documentati: prefetch F_RDADVISE 0%, predizione temporale degli expert −18% (hit 25%), predittore MLP del routing al 31% di accuratezza, "speculative early routing" −38%, compressione LZ4 −13%, mmap −5×, MTP in pareggio. A 2 bit l'output JSON si rompe. VERIFICATO (README). ⚠ Su memoria unificata il DMA dell'SSD rallenta la GPU, quindi non è direttamente trasferibile a x86.
- **colibri (repo).** https://github.com/JustVugg/colibri
  Idea: engine C a tier GPU/RAM/NVMe con cache LRU per layer, pinned hot set appreso dalle conversazioni (`.coli_usage`), un `pread` per expert, lookahead del router ("routing di GLM-5.2 prevedibile al 71,6% un layer avanti"), `DIRECT=1` (O_DIRECT, "spesso un grande vantaggio su NVMe veloci, neutro o peggio su altri"), **mirror su due NVMe con +37,5% in decode**, tier compresso ANS sperimentale, NUMA. Risultato su Inkling 975B: 0,25 tok/s (vedi §1). Nota: "MTP has also measured a 32% loss around 85% expert hit". VERIFICATO (README).

---

## 3. Area 2: quantizzazione a 2-3 bit, precisione mista MoE, pruning/merging, skipping

### 3.1 Quantizzazione generale a bassissimi bit

- **QuIP#.** Tseng et al. (Cornell). ICML 2024. https://arxiv.org/abs/2402.04396
  Idea: incoerenza con Hadamard randomizzato più VQ su lattice E8 (8 dimensioni) più fine-tuning. Risultato: SOTA ≤4 bpw (numeri non nell'abstract). VERIFICATO (abstract).
- **AQLM.** Egiazarian et al. (Yandex/IST). ICML 2024. https://arxiv.org/abs/2401.06118
  Idea: quantizzazione additiva multi-codebook appresa. Primo metodo Pareto-ottimale sotto i 3 bit; kernel GPU e CPU veloci. VERIFICATO (abstract).
- **QTIP.** Tseng et al. NeurIPS 2024 (spotlight). https://arxiv.org/abs/2406.11235
  Idea: **trellis-coded quantization** che separa la dimensione del codebook dal bitrate; codici "bitshift" calcolabili senza lookup. Risultato: SOTA per qualità e velocità (dettagli fuori dall'abstract). VERIFICATO (abstract).
- **HIGGS.** Malinovskii et al. arXiv 2411.17525; venue NAACL 2025 DA VERIFICARE. https://arxiv.org/abs/2411.17525
  Idea: un "teorema di linearità" collega l'errore ℓ2 per layer all'aumento di perplexity. Quantizzazione data-free con Hadamard più griglie MSE-ottime, e allocazione non uniforme dei bit per layer con programmazione dinamica. VERIFICATO (abstract). Rilevante perché giustifica un'allocazione dei bit **per expert** guidata dall'errore.
- **ik_llama.cpp: quant trellis IQ1_KT…IQ4_KT.** https://github.com/ikawrakow/ik_llama.cpp (PR #113, #441, #529)
  Idea: trellis ispirato a QTIP ("3INST"), con una variante intera per avere CPU ragionevoli. Ci sono anche expert residenti sulla CPU e una cache dinamica degli expert. Snippet: le prime versioni CPU erano "very slow"; la PR #529 introduce il trellis intero "con prestazioni CPU ragionevoli". DA VERIFICARE (snippet; PR non aperte).
- **QMoE.** Frantar, Alistarh. arXiv 2310.16795; venue MLSys 2024 DA VERIFICARE. https://arxiv.org/abs/2310.16795
  Idea: compressione sotto 1 bit (0,8 bpw) di SwitchTransformer-c2048 da 1,6T: da 3,2 TB a meno di 160 GB, con overhead runtime sotto il 5%. VERIFICATO (abstract). Funziona su Switch, molto ridondante; dubito che si trasferisca a MoE moderni a grana fine.
- **DeepSeek quantization analysis (DQ3_K_M).** Zhao et al. arXiv 2505.02390. https://arxiv.org/abs/2505.02390
  Idea: il 4 bit degrada poco rispetto a FP8 su DeepSeek-V3/R1; un 3 bit dinamico (DQ3_K_M) è paragonabile a Q4_K_M nella maggior parte dei task. VERIFICATO (abstract).
- **DFloat11.** Zhang et al. NeurIPS 2025. https://arxiv.org/abs/2504.11651
  Idea: codifica entropica **lossless** di BF16 (codici a lunghezza variabile) con decompressione su GPU. Risultato: −30% di dimensione con output bit-identici. VERIFICATO (abstract). Rilevante per il profilo `fullquality`: ~11 bit per peso invece di 16.
- **IsoMoE.** Gu et al. arXiv 2611.27604. https://arxiv.org/abs/2611.27604
  Idea: expert **lossless a 12 bit** con un layout calcolabile su CPU via AVX-512 dot-product; output bit-identici indipendentemente dal placement CPU/GPU. Risultato: decode 1,26× in media, max 1,54×. Nota dell'abstract: "la CPU decomprime i formati entropy-coded troppo lentamente per stare al passo con le letture dalla memoria". VERIFICATO (abstract). ⚠ Va tenuto presente per l'FSE di Agamemnon, che decodifica in uno slab (vedi gap).

### 3.2 Specifici per MoE (precisione mista, allocazione dei bit)

- **MC-MoE (Mixture Compressor).** Huang et al. ICLR 2025. https://arxiv.org/abs/2410.06270
  Idea: bit per expert allocati con programmazione lineare (importanza, frequenza, errore) più **pruning dinamico online** degli expert per i token poco importanti. Risultato: a 2,54 bit comprime il 76,6% del modello con −3,8% di accuratezza media; il pruning dinamico toglie un ulteriore 15% di parametri attivi con −0,6%. VERIFICATO (abstract).
- **QuantMoE-Bench.** Li et al. arXiv 2406.08155. https://arxiv.org/abs/2406.08155
  Idea: precisione fine per struttura (shared contro routed, per layer). Gli shared expert meritano più bit. Risultato: 65,35% contro 64,30% di GPTQ. VERIFICATO (abstract).
- **MxMoE.** Duanmu et al. arXiv 2505.05799; venue ICML 2025 DA VERIFICARE. https://arxiv.org/abs/2505.05799
  Idea: precisione mista co-progettata con i kernel GroupGEMM misti. Risultato: perplexity Wikitext-2 inferiore di 2,4 rispetto a GPTQ a 2,25 bit; fino a 3,4× rispetto alla precisione piena. VERIFICATO (abstract).
- **MoEQuant.** Hu et al. arXiv 2505.03804. https://arxiv.org/abs/2505.03804
  Idea: calibrazione bilanciata per expert (EBSS) e quantizzazione guidata dall'affinità token-expert. Risultato: oltre +10 punti su HumanEval per DeepSeekMoE-16B a 4 bit. VERIFICATO (abstract). Rilevante per l'imatrix di Agamemnon: gli expert rari hanno pochi campioni di calibrazione.
- **MiLo.** Huang et al. (UIUC). arXiv 2504.02658; venue MLSys 2025 DA VERIFICARE. https://arxiv.org/abs/2504.02658
  Idea: compensatori low-rank per expert su MoE quantizzati a 3 bit, senza calibrazione, con kernel a 3 bit per Tensor Core. VERIFICATO (abstract; numeri assenti).
- **KBVQ-MoE.** Xu et al. ICLR 2026. https://arxiv.org/abs/2602.11184
  Idea: VQ per MoE: le componenti dominanti condivise tra expert vengono estratte con SVD guidata da KLT, si quantizzano solo le parti specifiche dell'expert e si corregge il bias in uscita. VERIFICATO (abstract; numeri troncati).
- **Efficient Quantization of MoE with Theoretical Guarantees.** Chowdhury et al. (IBM). ICLR 2026. https://arxiv.org/abs/2604.06515
  Idea: bit per expert in base alla variazione della norma ℓ2 del router durante il training e alla varianza intra-neurone. Il 3 bit uniforme mantiene quasi tutto, il **2 bit uniforme degrada molto** (dallo snippet; l'abstract è coerente). VERIFICATO (abstract).
- **AlphaQ.** Yang et al. arXiv 2606.04980. https://arxiv.org/abs/2606.04980
  Idea: allocazione dei bit **senza calibrazione** basata sulla heavy-tailedness spettrale dei pesi di ogni expert (teoria HT-SR). VERIFICATO (abstract). ⚠ Utile perché per Inkling non esistono dati di training rappresentativi.
- **Q-Strata.** Lee, Chu, Song (SNU). EMNLP 2026. https://arxiv.org/abs/2608.30564
  Idea: allocazione dei bit bi-livello (frontiera di Pareto per blocco, poi un obiettivo a livello di modello). Batte MxMoE e GEMQ in perplexity a bassi bit. VERIFICATO (abstract). ⚠
- **DuoRate.** Guo et al. arXiv 2610.13328. https://arxiv.org/abs/2610.13328
  Idea: il "**store-read gap**": l'occupazione residente paga per tutti gli expert, il decode solo per quelli letti. Si salva **un solo stream di pesi leggibile per prefisso** e la precisione di lettura si alloca per workload. Risultato: su Qwen3-30B-A3B, 2,3 bpw letti superano ogni baseline di classe 2 bit di 6,3-47 punti; 2,9 bpw eguagliano i formati a 4 bit. VERIFICATO (abstract). ⚠ Concettualmente vicino ad APRO-MoE e SliceMoE.
- **DartMoQP.** Zhang et al. AAAI-27. https://arxiv.org/abs/2612.18252
  Idea: quantizzazione e pruning unificati a livello di micro-expert, con 0 bit come larghezza ammessa, risolto con programmazione dinamica. Risultato: a 1 bpw i punteggi medi passano da 0,30+ a 0,50+. VERIFICATO (abstract). ⚠

### 3.3 Pruning, merging e skipping dinamico

- **NAEE (Not All Experts are Equal).** Lu et al. ACL 2024. https://arxiv.org/abs/2402.14800
  Pruning post-training degli expert più **skipping dinamico** (salta il secondo expert se il suo peso è basso rispetto al primo). VERIFICATO (abstract; numeri assenti).
- **MC-SMoE.** Li et al. ICLR 2024. https://arxiv.org/abs/2310.01334
  Merge guidato dal routing, poi compressione low-rank. Fino a −80% di memoria e −20% di FLOP "virtualmente senza perdita". VERIFICATO (abstract).
- **HC-SMoE.** Chen et al. ICML 2025. https://arxiv.org/abs/2410.08589
  Merge tramite clustering gerarchico sugli output degli expert. VERIFICATO (abstract).
- **REAP.** Lasby et al. (Cerebras). arXiv 2510.13999. https://arxiv.org/abs/2510.13999
  Per i task generativi **il pruning batte il merging**. Criterio: gate del router × norma dell'attivazione. Risultato: quasi lossless sul codice con Qwen3-Coder-480B e **Kimi-K2 (1T)** al 50% di expert rimossi. VERIFICATO (abstract). Il pruning è testato su un modello della stessa taglia di Inkling.
- **Finding Fantastic Experts.** Jaiswal et al. arXiv 2504.05586. https://arxiv.org/abs/2504.05586
  Il dropping di expert danneggia soprattutto l'instruction following. VERIFICATO (abstract).
- **Harder Tasks Need More Experts (top-p routing).** Huang et al. arXiv 2403.07652. https://arxiv.org/abs/2403.07652
  Routing top-p, ma **richiede training**. +0,7% con meno del 90% dei parametri attivi. VERIFICATO (abstract).
- **Ada-K.** Yue et al. arXiv 2410.10456. https://arxiv.org/abs/2410.10456
  Allocatori di k appresi con PPO: −25% di FLOP e +20% di velocità. Nota: la sottomissione è contestata dagli stessi coautori (dal *comment*). VERIFICATO (abstract).
- **Training-Free Halving of Activated Experts.** Chen, Yao. arXiv 2609.04575. https://arxiv.org/abs/2609.04575: **molto rilevante**
  Idea: la rinormalizzazione dei pesi di routing calibra implicitamente il guadagno sul top-k di training. Se si riduce k a inferenza **bisogna attivare i top-k1 ma normalizzare con la massa dei top-k2** (k2 ≥ k di training). Risultato: Qwen3.6-35B-A3B da 8 a 4 expert, MMLU −4,65 punti con la rinormalizzazione standard contro −0,35 con k2=16; Qwen3.5-397B da 10 a 5 expert, −0,55 punti. Togliere del tutto la rinormalizzazione è catastrofico. VERIFICATO (abstract). ⚠
- **ACE.** Xu et al. arXiv 2609.05228. https://arxiv.org/abs/2609.05228
  Skipping senza training né calibrazione, con proxy spettrali offline e il top-1 sempre tenuto. A skipping 50% su Qwen3.6-35B: +4,15 pp rispetto alla baseline migliore. VERIFICATO (abstract). ⚠
- **CASE.** Zong et al. AAAI 2027. https://arxiv.org/abs/2612.18209
  Il gate è un cattivo indice dell'importanza: stimano il contributo marginale con un'approssimazione locale (~2% dei FLOP). Skippano il 50% degli expert mantenendo il 99% dell'accuratezza, fino a 1,5× di throughput. VERIFICATO (abstract). ⚠
- **Lynx.** Gupta et al. arXiv 2411.08982. https://arxiv.org/abs/2411.08982
  Rimappa le assegnazioni token→expert a bassa affinità dentro un batch per ridurre gli expert invocati: fino a 1,30× di throughput con meno di 1 pp di perdita. VERIFICATO (abstract).

---

## 4. Area 3: speculative decoding per MoE e in regime I/O-bound

### 4.1 Base

- **DeepSeek-V3 (MTP).** DeepSeek-AI. arXiv 2412.19437. https://arxiv.org/abs/2412.19437
  Modulo MTP riusato come drafter: "**acceptance rate of the second token prediction ranges between 85% and 90%**", che vale "**1.8 times TPS**". VERIFICATO (testo HTML, §5.4.3).
- **Inkling: 8 teste MTP.** Blog vLLM del 2026-07-15. https://vllm.ai/blog/2026-07-15-inkling
  "Inkling ships with 8 MTP heads … up to 9 tokens per forward step". Le teste sono **concatenate** (ognuna prende l'hidden state e il token di draft della precedente); ogni testa è un transformer a un layer con attenzione full o sliding e un **MLP denso**, tutto BF16. Risultato: **380 tok/s/utente con MTP8 (acceptance length media 4,5) contro 140 tok/s/utente senza MTP, su 4× GB200** (prompt da 8K, 1K token in uscita). vLLM ricalcola il KV delle teste MTP dopo un rifiuto, riusando gli hidden state cache. Gli shared expert fanno da "expert sink" (assorbono massa ma non sono selezionabili nel top-6). VERIFICATO (blog). ⚠ **Agamemnon oggi scarta le teste MTP (`model.mtp.*`).** La dimensione delle teste non l'ho verificata (DA VERIFICARE).
- **EAGLE-3.** Li et al. arXiv 2503.01840; venue NeurIPS 2025 DA VERIFICARE. https://arxiv.org/abs/2503.01840
  Predizione diretta del token con fusione di feature multi-layer ("training-time test"). Fino a 6,5× di speedup; 1,38× di throughput a batch 64 in SGLang. VERIFICATO (abstract).
- **Draft & Verify (self-speculative con salto di layer).** Zhang et al. ACL 2024. https://arxiv.org/abs/2309.08168
  Fino a 1,99× su LLaMA-2. VERIFICATO.
- **LayerSkip.** Elhoushi et al. (Meta). ACL 2024. https://arxiv.org/abs/2404.16710
  Richiede training con layer dropout. 1,82-2,16×. VERIFICATO.
- **SWIFT.** Xia et al. ICLR 2025. https://arxiv.org/abs/2410.06916
  Salto di layer adattivo al volo, senza training: 1,3-1,6×. VERIFICATO.
- **SuffixDecoding.** Oliaro et al. NeurIPS 2025 (spotlight). https://arxiv.org/abs/2411.04975
  Suffix tree su prompt e output precedenti con lunghezza adattiva: fino a 5,3× su workload agentici, 2,8× più veloce di EAGLE-2/3. VERIFICATO. È la generalizzazione naturale dell'n-gram lookup di Agamemnon.

### 4.2 Cosa succede agli expert durante la verifica

- **Utility-Driven SD for MoE (Cascade).** Saxena et al. (Georgia Tech/NVIDIA). arXiv 2506.20675. https://arxiv.org/abs/2506.20675
  **I token di draft attivano più pesi: movimento dati e tempo di verifica crescono di 2-3×**, fino a un rallentamento di 1,5×. Cascade accende o spegne la speculazione e sceglie K in base all'"utility". Risultato: rallentamento limitato al 5% e +7-14% rispetto a K statico (vLLM). VERIFICATO (abstract).
- **MoESD.** Huang et al. NeurIPS 2025 (spotlight). https://arxiv.org/abs/2505.19645
  A batch medio i MoE beneficiano della SD **più** dei densi; metrica "target efficiency"; fino a 2,29× su Qwen2-57B-A14B. VERIFICATO (abstract). Il loro regime è GPU e batch medio, non il nostro.
- **SpecMoEOff.** Wang et al. arXiv 2508.21706. https://arxiv.org/abs/2508.21706
  Usa la SD **per allargare il workload per expert in offloading**, con un roofline per CPU/GPU e un kernel di verifica dell'attenzione chunked su CPU. Fino a 2,5× in decode. VERIFICATO (abstract).
- **SP-MoE.** Chen et al. arXiv 2510.10302. https://arxiv.org/abs/2510.10302
  Prefetch speculativo degli expert ottenuto **passando l'output del draft al gate del target**, con un cutoff per layer. TPOT 1,07-3,5× migliore. VERIFICATO (abstract).
- **Specter.** Wang et al. ASPLOS 2027. https://arxiv.org/abs/2511.14102
  Un **draft MoE quantizzato** fornisce un lookahead multi-step dell'uso degli expert, su cui si organizzano movimento ed esecuzione prima della verifica. TPOT 1,50× in media (max 1,88×). VERIFICATO (abstract). ⚠
- **AcceptMoE.** Liang et al. AAAI 2027. https://arxiv.org/abs/2608.02989
  In verifica si attiva l'**unione** degli expert di tutti i nodi dell'albero. Restringono gli expert ammessi in base alla probabilità di commitment e alla **residenza in cache**. Risultato: 2,06× in offloading reale con −73,6/−77,1% di traffico H2D, accuratezza entro 0,27 pp (SGLang, bs=1). VERIFICATO (abstract). ⚠ Restringere gli expert cambia la distribuzione del modello.
- **DraftExpert.** D. Han. arXiv 2607.24434. https://arxiv.org/abs/2607.24434
  Un draft expert residente per layer distillato dal target; drafter shared + top-1 + draft expert. 1,45× in media, acceptance 84-87%, prefetch hit 86-88%. VERIFICATO (abstract). ⚠
- **S2-MoE.** Huang, Qiu, Li. arXiv 2608.15018. https://arxiv.org/abs/2608.15018
  Self-speculative in llama.cpp per l'edge, con espansione adattiva routing-aware e gating che favorisce il riuso. Fino a 5,3× (~2,0× in media). VERIFICATO (abstract). ⚠
- **CCAMoE.** Zhang et al. arXiv 2611.28550. https://arxiv.org/abs/2611.28550
  Il **drafting usa solo gli expert residenti** (niente pesi di draft separati); aggiornamenti della cache guidati dal draft; K scelto in base al costo. Fino a 2,33×. VERIFICATO (abstract). ⚠
- **SPICE.** Lyu et al. ASP-DAC 2027. https://arxiv.org/abs/2608.21240
  Prefetch speculativo; i miss a bassa confidenza vengono approssimati con surrogati low-rank più lo shared expert, il resto esatto va sulla CPU. Fino a 3,12× di TPOT. VERIFICATO (abstract). ⚠
- **SD for MoE: Expert Bytes, Kernel Bandwidth, Best Draft Length.** Y. Lan. arXiv 2610.34440. https://arxiv.org/abs/2610.34440
  Modello analitico (in parte verificato in Lean): il tempo di uno step è la somma dei byte richiesti diviso la banda effettiva. **La deduplicazione degli expert in verifica conviene solo se la frazione di byte risparmiati supera la perdita di banda del kernel**: in llama.cpp Metal/CUDA e MLX conviene solo da 5-8 token per passo, oppure mai. VERIFICATO (abstract). ⚠ Importante per il verify expert-major di Agamemnon: controllare che il kernel batched non perda banda rispetto al GEMV.
- **Ulteriori evidenze di sistema (⚠).**
  - Expert Tiering UMA (§2.2): MTP porta da 17,6 a 30,0 tok/s al 60% di residenza.
  - colibri: "MTP … 32% loss around 85% expert hit"; su DeepSeek V4 l'MTP è spento perché non conviene.
  - flash-moe: MTP in pareggio.
  - llama.cpp: MTP fuso a maggio 2026, ma secondo una fonte secondaria "MoE single-stream MTP is not a win on consumer hardware" (DA VERIFICARE).

  La letteratura è quindi **divisa**. L'MTP conviene quando lo step è dominato da costi fissi o da I/O che l'unione degli expert ammortizza. È neutro o in perdita quando lo step è limitato dalla banda dei byte degli expert e l'unione cresce quasi linearmente con K.

---

## 5. Area 4: KV cache per contesto lungo (rilevante per ~1M token su una macchina)

- **StreamingLLM.** Xiao et al. ICLR 2024. https://arxiv.org/abs/2309.17453
  Attention sink più finestra; stabile fino a 4M token. VERIFICATO.
- **KIVI.** Liu et al. ICML 2024. https://arxiv.org/abs/2402.02750
  Key quantizzate per canale, value per token, a 2 bit. Picco di memoria −2,6×, throughput 2,35-3,47×. VERIFICATO.
- **KVQuant.** Hooper et al. (Berkeley). NeurIPS 2024. https://arxiv.org/abs/2401.18079
  Key per canale e pre-RoPE, datatype non uniformi, outlier dense-and-sparse. Meno di 0,1 di perplexity persa a 3 bit; LLaMA-7B a 1M su un A100-80GB e 10M su 8 GPU. VERIFICATO.
- **Quest.** Tang et al. ICML 2024. https://arxiv.org/abs/2406.10774
  Per ogni pagina di KV si tengono min e max delle key; per ogni query si caricano solo le top-K pagine. Attenzione 2,23× più veloce, latenza 7,03× migliore. VERIFICATO.
- **InfiniGen.** Lee et al. OSDI 2024. https://arxiv.org/abs/2406.19707
  Speculazione dei token importanti per il layer successivo ("rehearsal" con parte di Wq e della key cache), prefetch del solo KV necessario. Fino a 3,00×. VERIFICATO.
- **ShadowKV.** Sun et al. (ByteDance/CMU). arXiv 2410.21465. https://arxiv.org/abs/2410.21465
  Key low-rank sulla GPU, value offloadate. 6× di batch, 3,04× di throughput (A100). VERIFICATO. Ma vedi 2604.08426: la proiezione low-rank delle key degrada nei task "context-intensive".
- **MagicPIG.** Chen et al. arXiv 2410.16179. https://arxiv.org/abs/2410.16179
  Campionamento LSH al posto del top-K, con attenzione calcolata **sulla CPU**. Fino a 5× in decode; 54 ms a 96K token su RTX 4090. VERIFICATO.
- **DuoAttention.** Xiao et al. arXiv 2410.10819. https://arxiv.org/abs/2410.10819
  KV pieno solo per le retrieval head. Con quantizzazione arriva a 3,3M token su un A100. VERIFICATO.
- **RetroInfer.** Chen et al. (MSR). VLDB 2026. https://arxiv.org/abs/2505.02922
  KV trattato come vector storage (wave index). Fino a 12,2× rispetto all'attenzione sparsa a 1M token. VERIFICATO.
- **NSA.** Yuan et al. (DeepSeek). arXiv 2502.11089. https://arxiv.org/abs/2502.11089
  Attenzione sparsa nativa addestrabile. VERIFICATO. Richiede pretraining, quindi non applicabile a Inkling.
- **DeepSeek-V3.2 (DSA, lightning indexer).** arXiv 2512.02556. https://arxiv.org/abs/2512.02556
  VERIFICATO (abstract: DSA). Anche questa è architetturale e non applicabile.
- **IndexCache.** Bai et al. (Zhipu). arXiv 2603.12201. https://arxiv.org/abs/2603.12201
  Le selezioni top-k sono molto simili tra layer consecutivi: si riusano gli indici, togliendo il 75% dell'indexer. Decode 1,48×. VERIFICATO. ⚠ L'idea di riusare la selezione tra layer è trasferibile ai soli 11 layer globali.
- **HiSparse.** Xie et al. (Stanford). arXiv 2608.07009. https://arxiv.org/abs/2608.07009
  KV completo in host, piccola cache GPU fissa, attenzione sparsa esatta; fino a 4,7× (in upstream SGLang). VERIFICATO. ⚠
- **ParisKV.** Qi et al. ICML 2026. https://arxiv.org/abs/2602.07721
  Retrieval del KV con selezione per collisione e reranking quantizzato, KV offloadato in CPU via UVA. A un milione di token: −17× di latenza rispetto a MagicPIG e −44× rispetto a PQCache. VERIFICATO. ⚠
- **NOVA-KV.** Fernández-Menduiña et al. arXiv 2608.04074. https://arxiv.org/abs/2608.04074
  Trasformate ottime per l'errore sui prodotti di attenzione più VQ a 2 bit per elemento. Su modelli ibridi quantizzano **solo i layer globali**. VERIFICATO. ⚠
- **One Million Tokens in 20GB.** Bergach. arXiv 2611.29092: **direttamente sulla famiglia Inkling**. https://arxiv.org/abs/2611.29092
  Su Inkling-2-Mini sfrutta tre proprietà delle architetture ibride NoPE: finestre sliding limitate, un **bias relativo a banda di 1.024 token con coda identicamente zero** e la normalizzazione RMS unitaria delle value. Con SRFT ortonormale più Lloyd-Max calibration-free comprime a ~2,06 bit (7,76× meno di bf16) **il prefisso lontano dei soli layer globali**, mantenendo esatta la finestra locale di 1.024 token. Risultato: 9,52 tok/s a 1.048.576 token in 19,49 GiB (4,37 GiB di KV) su un Mac mini M6 da 32 GB; 3,06 bit lossless (ΔPPL −0,007), 2,06 bit +0,130. VERIFICATO (abstract). ⚠ Va verificato se il bias relativo di Inkling 1 (`rel_extent=1024`, oggi implementato in Agamemnon come `clamp(pos−t, 0, span−1)`) ha davvero coda costante o zero oltre la banda. In ogni caso le key **non hanno RoPE**, quindi il problema "pre-RoPE" di KVQuant non si pone.
- **KV Cache Offloading for Context-Intensive Tasks.** Bocharnikov et al. (HSE/Yandex). arXiv 2604.08426. https://arxiv.org/abs/2604.08426
  I metodi di offload, con key low-rank e landmark, degradano molto sui task che estraggono molta informazione. VERIFICATO. ⚠ Avvertenza contro le valutazioni fatte solo con needle-in-a-haystack.
- **Blog vLLM su Inkling.** "Inkling currently uses BF16 for global attention, which can become a bottleneck in both compute and KV cache capacity"; FP8 è pianificato. Accuratezza NIAH NVFP4: esatta fino a 221K, −2,73 pp a 586-805K, −10 pp a 878K (in parte varianza). VERIFICATO (blog).

---

## 6. Area 5: kernel CPU e GPU, Apple e memoria unificata

- **T-MAC.** Wei et al. (MSRA). EuroSys 2025. https://arxiv.org/abs/2407.00088
  mpGEMM su CPU basato su **lookup table** (bit-wise LUT), con costo lineare nella larghezza in bit. Fino a 4× rispetto a llama.cpp; BitNet-3B a 30 tok/s su un core e 71 su otto (M2 Ultra). VERIFICATO. Candidato per gli int2 e vq2 di Agamemnon, dove il dequant scalare costa.
- **MARLIN.** Frantar et al. (IST). arXiv 2408.11743; venue PPoPP 2025 DA VERIFICARE. https://arxiv.org/abs/2408.11743
  Kernel int4 × fp16 vicini al 4× ideale fino a batch 16-32; fino a 2,8× end-to-end in vLLM. VERIFICATO. Riferimento per la GPU MoE offload.
- **KTransformers AMX** (vedi §2.1): kernel specializzati per AMX, "3,98×" rispetto all'implementazione esistente in un microbenchmark (dal PDF, contesto non approfondito).
- **Evidenza negativa su AMX in decode.** PR #52 di FreeToken (https://github.com/FlashML-org/FreeToken/pull/52): il kernel resta limitato dalla banda di memoria (avx2 60,7 GB/s, avx512f 64,9, avx512bf16 67,0). Per riempire un tile AMX servono ~16 token sullo stesso expert, quindi AMX conta in **prefill**, non in decode a batch 1. DA VERIFICARE (snippet).
- **HeteroMoE** (§2.2): un kernel AVX-512 VNNI con righe di peso nelle lane e `vpdpbusd` con broadcast incorporato pareggia (1,00-1,03×) i kernel llamafile di KTransformers. VERIFICATO (abstract per HeteroMoE; dettaglio del kernel dallo snippet).
- **Cloud-Grade SLOs** (OSDI'26, §2.2): kernel FP8 AVX-512 e parallelismo fine, 28 tok/s su DeepSeek-V3 INT4. VERIFICATO (abstract).
- **Pipeline-Native Transformers / cflow.** T. Poperszky. arXiv 2608.23841. https://arxiv.org/abs/2608.23841
  Pesi salvati in **tile grandi quanto la L2, in ordine di consumo**: 7,29× meno miss L1D rispetto al row-major. MoE da 30,9B a 5,94 tok/s su Ice Lake con 32 vCPU (llama.cpp 4,75 su un denso di taglia simile); overlap con un tier expert su disco fino a 1,68×. VERIFICATO (abstract). ⚠ Report di un solo autore.
- **Apple e memoria unificata.** LLM in a flash (§2.1), flash-moe (§2.2: su M3 Max l'mmap degli expert è 5× più lento del `pread`, prefetch e predittori inutili, MLX/Metal), Expert Tiering UMA (DGX Spark), One Million Tokens in 20GB (M6). Su macchine a memoria unificata l'I/O dell'SSD **compete** con la banda della GPU, quindi le conclusioni su overlap e prefetch non valgono per x86 con DRAM separata.
- **llama.cpp e ik_llama.cpp.** `--n-cpu-moe`, `-ot exps=CPU`, `--moe-cache-mib` (cache GPU per expert tenuti sulla CPU), MTP (`--spec-type draft-mtp`) e modalità n-gram. Fonte secondaria e issue: https://github.com/changtimwu/vastai-exp/issues/19. DA VERIFICARE.

---

## 7. Area 6: scheduling, overlap I/O-calcolo, batching tra richieste per riusare gli expert

- **Klotski.** Fang et al. arXiv 2502.06888. https://arxiv.org/abs/2502.06888
  Pipeline multi-batch expert-aware per riempire le bolle tra I/O e calcolo; prefetcher basato sulla correlazione. Fino a 85,12× di throughput. VERIFICATO.
- **MoE-Gen.** Xu et al. (Edinburgh). arXiv 2503.09716. https://arxiv.org/abs/2503.09716
  "Module-based batching": i token si accumulano in host e si lanciano batch grandi per modulo. Throughput 8-31× rispetto a FlexGen, MoE-Lightning e DeepSpeed (offline). VERIFICATO.
- **MoE-Lightning** (§2.1), **ExpertFlow** (token scheduler per route simili, §2.1), **Lynx** (§3.3), **APRO-MoE** (19,75× e 9,86× di throughput aggregato a 16 richieste concorrenti, §2.2), **Ostinato** (sessioni di agenti, fino a 8 sessioni concorrenti, §2.2).
- **CoX-MoE.** Son et al. (KAIST). DAC '26. https://arxiv.org/abs/2605.17889
  Esecuzione "coalesced" degli expert (batch ordinario invece di micro-batch) con co-esecuzione CPU AMX e GPU. 7,1× rispetto a FlexGen e 2,4× rispetto a MoE-Lightning. VERIFICATO. ⚠
- **AdaOffload.** Zheng et al. arXiv 2611.10219. https://arxiv.org/abs/2611.10219
  Offload multi-GPU adattivo, modelli da 284B a 753B. 1,9-15,5×. VERIFICATO. ⚠
- **KTransformers Expert Deferral** (§2.1): una forma di overlap ottenuta rilassando la dipendenza tra layer, con un piccolo costo in accuratezza.

---

## 8. Gap analysis: cosa ha Agamemnon e cosa fa lo SOTA

| Area | Agamemnon oggi | Cosa fa lo SOTA (dic. 2026) | Gap principale |
|---|---|---|---|
| **Cache e eviction** | LFRU, pin del ~60% più caldo, slab LFU per FSE | Belady con lookahead (2,1× meno copie di LRU, 96% del guadagno con 16 token di domanda futura), Least-Stale (SpecMD), cache appresa (FlashMoE +51% di hit), Belady probabilistico con forecast (SeqMoE) | Nessuna policy usa la **domanda futura stimata**. Non c'è un simulatore offline su tracce reali per confrontare le policy. |
| **Predizione e prefetch** | Previous-token picks; pilot del router del layer successivo sull'hidden corrente; prefetch al momento del routing | Gate dei layer adiacenti (Fate, colibri al 71,6% un layer avanti), prerouter appreso usato *come* routing (Edge0), seq2seq multi-step (SeqMoE), draft che guida il prefetch (SP-MoE, Specter) | L'accuratezza del pilot su Inkling **non è misurata o pubblicata**. Il lookahead è di un solo layer: con SSD da 50-100 µs a 2-3 ms per expert int4 può non bastare. |
| **I/O** | mmap più pread e io_uring opt-in, FSE −27% di byte | O_DIRECT su slot registrati (UMA tiering), mirror su più NVMe (+37,5% in colibri), pread invece di mmap (flash-moe: mmap −5×) | Già in roadmap: O_DIRECT, pread-into-slab, multi-drive. Ancora non fatto. |
| **Ibrido CPU/GPU** | GPU con cache VRAM LRU di expert int4; gli expert mancanti si ricaricano via PCIe | Calcolare i miss sulla CPU e solo gli hot sulla GPU (Fiddler, Ostinato, HeteroMoE, Apex); Expert Deferral; pool statico cross-layer | La GPU fa LRU con upload sul miss. Con 12 GB di VRAM conviene invece un **pool statico di hot expert** e i miss sulla CPU, senza upload in decode. |
| **Quantizzazione** | int8/int4/int2 adattivo/vq2, misto hot int4/cold int2 per popolarità, imatrix, rANS lossless | Allocazione per expert su errore o sensibilità (MC-MoE, HIGGS, Q-Strata, AlphaQ senza calibrazione), shared a più bit (QuantMoE-Bench), Hadamard/incoerenza più trellis o VQ (QTIP, ik IQ*_KT), formato annidato o prefix-readable (APRO-MoE, DuoRate, SliceMoE) | Il misto è a soli **due livelli e statico per popolarità**. Mancano la rotazione di Hadamard prima dell'int2 e una base low-bit con raffinamento letto da SSD. |
| **Skipping e top-k** | `AGA_TOPK`/`AGA_TOPP` con **rinormalizzazione sugli expert tenuti (più gli shared)**; autotune | Normalizzare con la massa del top-k2 ≥ k di training (Training-Free Halving); skipping per contributo (CASE, ACE); NAEE | Il punto più economico: oggi ridurre k **sposta massa verso i rimanenti e verso gli shared sink**, cosa che la letteratura indica come la causa principale della perdita. |
| **Speculative decoding** | n-gram con verifica batched expert-major, throttle EMA, off di default | MTP nativo (Inkling ha 8 teste, acceptance media 4,5 su GPU), SuffixDecoding, Cascade (utility), AcceptMoE e CCAMoE (verifica residency-aware), SP-MoE (draft → prefetch) | **Le teste MTP di Inkling vengono scartate.** Manca un drafter per la prosa libera, che è esattamente il caso dove l'n-gram fallisce. |
| **KV e contesto lungo** | KV BF16 in RAM, finestra sliding gestita | Quantizzazione del prefisso lontano dei soli layer globali (One Million Tokens in 20GB, NOVA-KV), top-k a pagine (Quest, HiSparse, ParisKV), riuso della selezione tra layer (IndexCache) | A 1M token servono ~47 GB di KV BF16 letti **per ogni token**: oltre ~200K domina il decode. |
| **Kernel CPU** | int8×int4 con AVX2/VNNI, fused dequant | Layout in tile L2 (cflow), kernel vicini alla banda STREAM (815 GB/s su dual socket), AMX solo per il prefill, LUT per i low-bit (T-MAC) | Manca una misura "banda effettiva del kernel / STREAM" per int4, int2 e vq2, e manca la consapevolezza NUMA. |
| **Batching** | richieste serializzate | Module-based batching (MoE-Gen), unione expert-major tra richieste (APRO a 16 richieste), Lynx | Rilevante solo per l'uso multi-utente. |

---

## 9. Ipotesi di ricerca, ordinate per impatto atteso / costo

Valgono per decode su macchina singola con il working set di expert più grande della RAM (I/O-bound), salvo dove indicato. "Costo" è una stima di impegno ingegneristico.

### H1. Rinormalizzazione sulla massa di riferimento quando si riduce il top-k (costo: minimo, poche righe)
- **Razionale**: 2609.04575 (Qwen3.6, Qwen3.5-397B) e il codice di Agamemnon (`model.cpp`, dove Z è la somma su `idx` ridotto più gli shared).
- **Modifica**: con `AGA_TOPK=k1` o `AGA_TOPP` si eseguono solo i top-k1, ma si calcola il softmax di combinazione su top-k2 routed più shared, con k2 ∈ {6, 8, 12}, e si scartano i termini degli expert non eseguiti senza ridistribuirne la massa.
- **Predizione misurabile**: a `AGA_TOPK=3`, l'aumento di perplexity rispetto a top-6 nell'`evaluate` si riduce di **≥50%** con k2=6. Tok/s invariati (stessi byte). Effetto più forte a k1=2.
- **Test**: `agamemnon evaluate` (perplexity fissa) più un sottoinsieme di MMLU o GSM8K (anche 200 item), con k1 ∈ {2, 3, 4} e k2 ∈ {kept, 6, 8, 12}. Il paper avverte che perplexity e accuratezza preferiscono k2 diversi, quindi servono entrambe. Correggere anche l'autotune, che oggi assume che la qualità dipenda solo da k.
- **Bonus**: lo stesso meccanismo permette uno **skip sui miss** che non sbilancia i pesi (vedi H5).

### H2. Simulatore offline di tracce di routing ed eviction con lookahead (Belady-k / Least-Stale) (costo: basso)
- **Razionale**: 2611.15842 (Belady 2,1× meno copie di LRU; 16 token di lookahead recuperano il 96%); SpecMD (LRU e LFU sbagliano l'assunzione di località); SeqMoE.
- **Modifica**: (a) dump per token e layer degli expert scelti, con i pesi (estendendo `--freq-out`). (b) Simulatore in Python di LRU, LFU, LFRU attuale, pin, Least-Stale, Belady-oracle e Belady con domanda futura stimata da: pilot del layer successivo, pick del token precedente, draft MTP. (c) Implementare la policy migliore come score di eviction nell'`ExpertManager`.
- **Predizione**: a parità di capacità di RAM (dal 30 al 60% del set int4), Belady-oracle riduce i miss di **≥1,5×** rispetto a LFRU. Una policy realizzabile con lookahead stimato recupera **≥40%** di quel gap, quindi in regime I/O-bound **+10-25% di tok/s**.
- **Test**: hit rate e GB/token simulati contro misurati (`evaluate`: expert I/O), su 3 workload (chat, codice, documento lungo).
- **Nota**: il simulatore serve anche per H3, H5 e H8: è un'infrastruttura comune.

### H3. Teste MTP native di Inkling come drafter, con verifica expert-major e prefetch guidato dal draft (costo: medio)
- **Razionale**: blog vLLM (8 teste concatenate, acceptance media 4,5 su GB200); DeepSeek-V3 (85-90% sul 2° token, 1,8×); UMA tiering (17,6 → 30,0 tok/s al 60% di residenza); SP-MoE e Specter (il draft guida il prefetch). Rischi: Cascade (unione degli expert 2-3×), colibri (−32% a ~85% di hit), flash-moe (pareggio), 2610.34440 (la dedup conviene solo se il kernel batched non perde banda).
- **Modifica**: non scartare `model.mtp.*` (oggi il quantizzatore lo fa); forward delle teste (attenzione con il proprio KV più MLP denso BF16, eventualmente int8); draft da K=1 a 3 teste; verifica con il `forward_batch_logits` esistente; i routing previsti per i token di draft (passando l'hidden di draft ai gate del target, come SP-MoE) alimentano il prefetch; throttle per utility come Cascade (byte/token accettato), al posto della sola EMA sull'acceptance.
- **Predizione**: in regime I/O-bound (hit 40-70%) con prosa libera, **1,4-2,0× di tok/s** a K=2-3 e acceptance per testa ≥70%; GB da SSD per token accettato −30-45%. In regime residente e compute-bound: **≤1,1×**, o negativo senza throttle.
- **Test**: `evaluate` con `AGA_SPEC=mtp` contro off contro n-gram; metriche: acceptance per profondità, unione di expert per step di verifica rispetto a K+1 volte quella per token, GB/token, p50/p99. Verificare greedy bit-identico.
- **Da verificare prima**: dimensione e formato delle teste MTP nel checkpoint (non verificato) e se richiedono il KV della propria attenzione full.

### H4. Miss handling consapevole del peso: lettura lazy o skip per l'expert di peso minimo, con normalizzazione corretta (costo: basso-medio)
- **Razionale**: KTransformers Expert Deferral (≤0,5% di accuratezza con 3/8 differiti), HOBBIT (miss a bassa precisione), NAEE e CASE, PSR (determinismo).
- **Modifica**: se al momento del calcolo un expert routed non è residente e il suo peso di combinazione è sotto una soglia τ, o è l'ultimo dei 6:
  - (a) **skip** con la normalizzazione di H1;
  - (b) **deferral** al residuo del layer successivo, quando arriva;
  - (c) se esiste, una copia int2 residente.

  Per la riproducibilità, la decisione deve dipendere da uno stato **logico** deterministico (lo stato di cache simulato, come in PSR), non dal timing reale dell'I/O.
- **Predizione**: con τ che salta ≤10% degli expert-token, **p99 del decode −30%** e tok/s **+15-30%** in regime I/O-bound, con ΔPPL ≤ +0,03 (con H1) sul passaggio di `evaluate`.
- **Test**: sweep di τ; perplexity più GSM8K; varianza dell'output tra due run (deve essere zero con lo stato logico).

### H5. Precisione annidata: base int2 residente per tutti gli expert più raffinamento letto da SSD solo dove serve (costo: medio-alto)
- **Razionale**: APRO-MoE (decode 2,1-2,6× rispetto alla baseline SSD più veloce, entro 0,3 pp dall'alta precisione), DuoRate (store-read gap; 2,9 bpw letti ≈ 4 bit), SliceMoE (Matryoshka per troncamento), HOBBIT.
- **Modifica**: formato in cui l'int4 di ogni expert = base 2 bit (MSB, residente in RAM: ~250 GB per Inkling) più residuo 2 bit (LSB su SSD, letto solo per gli expert con peso alto, per esempio i top-2 di 6, o con gate cumulato sopra una soglia). Il kernel lavora su base sola o base più residuo. Confrontarlo con l'int2 adattivo attuale, perché l'MSB di un int4 uniforme è peggiore di un codebook Lloyd-Max: valutare anche un residuo su griglia non uniforme.
- **Predizione**: con RAM ≈ dimensione dell'int2, tok/s ≥ 0,8× quelli dell'int2 residente, chiudendo **≥60% del gap di perplexity** tra int2 e int4. Contro il `--mixed` statico attuale, a parità di byte letti per token, perplexity migliore di ≥30% del gap.
- **Test**: `evaluate` (perplexity, tok/s, GB/token) a RAM vincolata (`AGA_RAM_FRACT`), più GSM8K perché la letteratura (DuoRate) dice che i task di decode lungo amplificano le differenze.

### H6. KV a bassa precisione solo per il prefisso lontano degli 11 layer globali, più top-k a pagine (costo: medio; impatto solo a contesto lungo)
- **Razionale**: 2611.29092 (famiglia Inkling: bias relativo a banda 1.024, SRFT più Lloyd-Max a ~2-3 bit, lossless a 3,06 bit); NOVA-KV (quantizzare solo i layer globali); Quest e HiSparse e ParisKV (top-k); IndexCache (selezione condivisa tra layer).
- **Modifica**: (a) K e V dei layer globali oltre la finestra degli ultimi 1.024 token a 3-4 bit, con rotazione SRFT o Hadamard e Lloyd-Max per canale, senza calibrazione; finestra recente in BF16. (b) Opzionalmente, metadati min/max per pagina (Quest) per leggere solo le top pagine. Verificare prima l'ipotesi sul bias oltre `rel_extent`.
- **Predizione**: a 256K-1M token, memoria KV da ~47 GB a **≤12 GB** a 3 bit; tempo di attenzione per token **−3-4×**; ΔPPL ≤ +0,02 a 3 bit; con Quest, un ulteriore 2-4× sull'attenzione. La RAM liberata va alla cache degli expert, con un effetto indiretto sull'hit rate.
- **Test**: perplexity su documento lungo e passkey o RULER-like a 32K, 128K, 512K; misurare ms di attenzione per token. Usare anche un task context-intensive (2604.08426 avverte che il solo NIAH inganna).

### H7. Più dischi, O_DIRECT, letture coalescenti (costo: basso se c'è l'hardware; è ingegneria più che ricerca)
- **Razionale**: colibri (mirror su 2 NVMe: +37,5% in decode; O_DIRECT dipende dal device); UMA tiering (letture non bufferizzate in slot registrati); flash-moe (mmap −5× rispetto a pread).
- **Predizione**: in regime I/O-bound, tok/s **cresce quasi linearmente con la banda aggregata di lettura** (≥1,6× con 2 NVMe su controller indipendenti) finché la quota da SSD non scende sotto il tempo di calcolo. O_DIRECT dà +10-30% sui NVMe PCIe4/5, ≤0 su RAID o HDD.
- **Test**: `fio` per la banda di riferimento, poi `evaluate` su 1 o 2 dischi e con o senza O_DIRECT, riportando GB/s effettivi rispetto a `fio`.

### H8. Routing cache-aware deterministico (PSR) come profilo "fast" opt-in (costo: medio; rischio di qualità)
- **Razionale**: Cache-Prior (2× su mobile), PSR (2,2× rispetto a LRU esatto, +0,1/+0,5 punti), contro SpecMD e 2611.15842 (la sostituzione e i set congelati costano ≥0,067 nat).
- **Predizione**: con un bonus di logit β verso gli expert residenti nella cache logica, i GB da SSD per token scendono di **1,5-2×** con ΔPPL tra +0,05 e +0,15. Peggio di H1+H4 alla stessa velocità su GSM8K.
- **Test**: confronto alla pari in tok/s contro H1+H4 e contro `AGA_TOPK`. Se non vince il confronto Pareto, non va in produzione. Va segnalato come "cambia il modello".

**Escluse o deprioritizzate**:
- **Predittori appresi del routing** (Edge0, ExpertFlow, ProMoE): richiedono training e flash-moe riporta il 31% di accuratezza su un MLP; prima va misurato quanto è accurato il pilot attuale (H2).
- **Merging degli expert** (REAP mostra che il pruning lo batte).
- **AMX per il decode** (limitato dalla banda).
- **Batching multi-richiesta** (non è l'obiettivo single-user, ma l'unione expert-major esistente è già la base).

---

## 10. Avvertenze ed evidenze deboli

1. Quasi tutti i numeri di §2.2, §3.2 (parte), §4.2 e §5 (parte) vengono da **preprint di luglio-dicembre 2026**. Ne ho verificato esistenza e abstract via API arXiv, non il testo, la riproducibilità o la ricezione. Diversi sono di uno o due autori, o sono report tecnici (cflow, PSR, Edge0, One Million Tokens in 20GB, SD-for-MoE di Lan).
2. Le fonti su Inkling (blog vLLM, README colibri) sono **primarie ma non peer-reviewed**. La dimensione delle teste MTP e il comportamento del bias relativo oltre `rel_extent` in Inkling 1 vanno verificati sul checkpoint.
3. I risultati su Apple e memoria unificata (flash-moe, UMA tiering, SRFT su M6) non si trasferiscono automaticamente a x86 con DRAM e NVMe separati.
4. Le venue marcate "DA VERIFICARE" (Pre-gated MoE/ISCA'24, AdapMoE/ICCAD'24, MoE-Lightning/ASPLOS'25, QMoE/MLSys'24, MxMoE/ICML'25, MiLo/MLSys'25, HIGGS/NAACL'25, EAGLE-3/NeurIPS'25, MARLIN/PPoPP'25) non sono verificate: il campo *comment* di arXiv non le riporta.
5. Le informazioni su llama.cpp (MTP fuso, `--moe-cache-mib`), sulle quant trellis di ik_llama.cpp e la PR AMX di FreeToken vengono da snippet o fonti secondarie: DA VERIFICARE.
6. Le stime di §1 sono mie (aritmetica su `config.json` e sul formato di `quantize.py`: scale e zero fp32 per gruppo da 128), non misure.
