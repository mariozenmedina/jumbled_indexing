import matplotlib.pyplot as plt
import numpy as np
import time

# ============================================================
# 1) Utilitários básicos
# ============================================================

def windonize_table(table: np.ndarray) -> None:
    """
    Ajuste monotônico padrão:
      - varredura reversa garante T[i] >= T[i+1]-1
      - varredura direta garante T[i] >= T[i-1]
    """
    for i in range(table.size - 2, -1, -1):
        table[i] = max(table[i], table[i + 1] - 1)
    for i in range(1, table.size):
        table[i] = max(table[i], table[i - 1])


def get_counted(array: np.ndarray) -> np.ndarray:
    """
    Retorna a lista de runs (comprimentos de blocos consecutivos),
    começando pelo símbolo array[0].

    Ex.: 1 1 0 0 0 1 -> [2, 3, 1]
    """
    if array.size == 0:
        return np.array([], dtype=np.int32)

    runs = []
    cnt = 1
    for i in range(1, array.size):
        if array[i] == array[i - 1]:
            cnt += 1
        else:
            runs.append(cnt)
            cnt = 1
    runs.append(cnt)
    return np.array(runs, dtype=np.int32)


def max_ones_substring(str_array: np.ndarray, window_size: int) -> np.ndarray | None:
    """
    Encontra (por varredura simples) a substring contígua de tamanho window_size
    com a maior quantidade de '1' e a retorna.

    Retorna None se window_size < 5 ou se window_size > len(str_array).
    """
    n = len(str_array)
    if window_size < 5 or window_size > n:
        return None

    # Converte para um vetor booleano "é 1" de forma robusta (int/bool/str)
    if str_array.dtype.kind in ("U", "S", "O"):  # strings/obj
        ones = (str_array == "1")
    else:  # numérico/bool
        ones = (str_array == 1)

    cur = int(ones[:window_size].sum())
    best = cur
    best_start = 0

    # Sliding window O(n)
    for i in range(window_size, n):
        cur += int(ones[i]) - int(ones[i - window_size])
        if cur > best:
            best = cur
            best_start = i - window_size + 1

    return str_array[best_start:best_start + window_size]


# ============================================================
# 2) JBM2017 (validador)
# ============================================================

def jbm2017_index(counted_1_0_1: np.ndarray, table: np.ndarray) -> None:
    """
    counted_1_0_1:
      sequência de runs começando com run de 1 e terminando com run de 1:
      [ones0, zeros0, ones1, zeros1, ones2, ...] (tamanho ímpar)

    Preenche table[L] = max #1s em alguma janela de comprimento L que
    começa e termina em run de 1 (depois windonize completa o resto).
    """
    m = counted_1_0_1.size
    if m == 0:
        return

    for i in range(0, m, 2):
        ones = int(counted_1_0_1[i])
        zeros = 0
        length = ones
        if length < table.size:
            table[length] = max(table[length], ones)

        for j in range(i + 2, m, 2):
            zeros += int(counted_1_0_1[j - 1])  # run de 0 entre runs de 1
            ones  += int(counted_1_0_1[j])      # próxima run de 1
            length = ones + zeros
            if length < table.size:
                table[length] = max(table[length], ones)


def jumbled_matching_2017(array: np.ndarray, table: np.ndarray) -> None:
    """
    Constrói Tmax[L] via JBM2017 (runs) e ajusta com windonize_table.
    Assumimos array binário (0/1).
    """
    if array.size == 0:
        return

    counted = get_counted(array)

    # Mantém apenas a parte que começa e termina em 1 (remove runs de 0 nas bordas)
    if array[0] == 0 and counted.size > 0:
        counted = counted[1:]
    if array[-1] == 0 and counted.size > 0:
        counted = counted[:-1]

    if counted.size == 0:
        windonize_table(table)
        return

    jbm2017_index(counted, table)
    windonize_table(table)


# ============================================================
# 3) Radix (corte pelas pontas com cache de comparação)
# ============================================================

def radix_algorithm(array: np.ndarray, table: np.ndarray) -> None:
    """
    Radix por cortes laterais (heurística):
      - corta as pontas comparando cada ponta para maximizar a quantidade de 1s
      - se pontas forem iguais, avança para dentro e armazena (cache) o deslocamento
      - indexa a cada etapa SOMENTE se a substring atual começar e terminar em 1
      - ao final roda windonize_table(table)
    """
    n = array.size
    if n == 0:
        return

    pref1 = np.zeros(n + 1, dtype=np.int32)
    pref1[1:] = np.cumsum(array, dtype=np.int32)

    def ones_in(l: int, r: int) -> int:
        return int(pref1[r + 1] - pref1[l])

    def zeros_in(l: int, r: int) -> int:
        length = r - l + 1
        return length - ones_in(l, r)

    l, r = 0, n - 1
    k = 0  # cache de lookahead quando array[l] == array[r]

    def try_index(l: int, r: int) -> None:
        if l <= r and array[l] == 1 and array[r] == 1:
            length = r - l + 1
            if length < table.size:
                table[length] = max(table[length], ones_in(l, r))

    try_index(l, r)

    while l < r:
        if zeros_in(l, r) == 0:
            break

        if k > (r - l) // 2:
            k = 0

        aL = array[l]
        aR = array[r]

        if aL == 0 and aR == 1:
            l += 1
            k = max(0, k - 1)
            try_index(l, r)
            continue
        if aL == 1 and aR == 0:
            r -= 1
            k = max(0, k - 1)
            try_index(l, r)
            continue

        if aL != aR:
            # fallback defensivo
            if aL == 0:
                l += 1
            else:
                r -= 1
            k = max(0, k - 1)
            try_index(l, r)
            continue

        # Pontas iguais: lookahead usando cache k
        while (l + k) < (r - k) and array[l + k] == array[r - k]:
            k += 1
            if (l + k) >= (r - k):
                break

        if (l + k) >= (r - k):
            if array[l] == 0:
                l += 1
            elif array[r] == 0:
                r -= 1
            else:
                r -= 1
            k = 0
            try_index(l, r)
            continue

        left_val = array[l + k]
        right_val = array[r - k]

        if left_val < right_val:
            l += 1
        elif left_val > right_val:
            r -= 1
        else:
            r -= 1

        k = max(0, k - 1)
        try_index(l, r)

    windonize_table(table)


# ============================================================
# 4) Visualizações: pequenos múltiplos e heatmap
# ============================================================

def plot_small_multiples(
    curves: dict[int, np.ndarray],
    *,
    alfabetos: tuple[int, ...],
    xlabel: str,
    ylabel: str,
    title: str,
    sharey: bool = True
) -> None:
    """
    Um subplot por alfabeto (muito mais legível do que 4 linhas no mesmo eixo).
    """
    alfabetos = tuple(a for a in alfabetos if a in curves)
    k = len(alfabetos)
    if k == 0:
        raise ValueError("Nenhum alfabeto presente em curves.")

    # Layout simples: 2x2 para 4; senão aproxima por sqrt
    if k == 4:
        rows, cols = 2, 2
    else:
        rows = int(np.floor(np.sqrt(k)))
        cols = int(np.ceil(k / max(rows, 1)))
        if rows * cols < k:
            rows += 1

    fig, axes = plt.subplots(rows, cols, sharex=True, sharey=sharey)
    axes = np.array(axes).reshape(-1)

    if sharey:
        all_vals = np.concatenate([curves[a] for a in alfabetos])
        y_min = float(np.nanmin(all_vals))
        y_max = float(np.nanmax(all_vals))

    for idx, a in enumerate(alfabetos):
        ax = axes[idx]
        ax.plot(curves[a])
        ax.set_title(f"|Σ|={a}")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.25)
        if sharey:
            ax.set_ylim(y_min, y_max)

    for j in range(k, len(axes)):
        fig.delaxes(axes[j])

    fig.suptitle(title)
    fig.tight_layout()
    plt.show()


def plot_heatmap(
    curves: dict[int, np.ndarray],
    *,
    alfabetos: tuple[int, ...],
    xlabel: str,
    cbar_label: str,
    title: str,
    vmin=None,
    vmax=None
) -> None:
    """
    Heatmap (alfabeto x L), útil para ver regiões problemáticas sem sobreposição de linhas.
    """
    alfabetos = tuple(a for a in alfabetos if a in curves)
    if len(alfabetos) == 0:
        raise ValueError("Nenhum alfabeto presente em curves.")

    mat = np.vstack([curves[a] for a in alfabetos])

    plt.figure()
    im = plt.imshow(mat, aspect="auto", origin="lower", cmap="magma", vmin=vmin, vmax=vmax)
    plt.colorbar(im, label=cbar_label)

    plt.xlabel(xlabel)
    plt.ylabel("Alfabeto |Σ|")
    plt.yticks(range(len(alfabetos)), [str(a) for a in alfabetos])
    plt.title(title)
    plt.show()


# ============================================================
# 5) Experimento: múltiplos alfabetos + plots melhorados
# ============================================================

def _binarize_from_alphabet(raw: np.ndarray, alfabeto: int) -> np.ndarray:
    """
    Converte uma palavra sobre [0..alfabeto-1] para binária:
      - símbolo '1' vira 1
      - qualquer outro vira 0
    """
    arr = raw.astype(np.int32, copy=False)
    if alfabeto > 2:
        arr = arr.copy()
        arr[arr != 1] = 0
    return arr


def run_experiment_multi_alphabets(
    qtd_strings: int,
    size: int,
    alfabetos: tuple[int, ...] = (2, 4, 8, 16),
    seed: int | None = None,
    make_heatmaps: bool = True,
    make_small_multiples: bool = True
) -> None:
    """
    Executa o experimento para vários alfabetos e gera visualizações mais legíveis:
      - pequenos múltiplos (1 subplot por alfabeto)
      - heatmaps (alfabeto x L)
    """
    rng = np.random.default_rng(seed)
    n = size

    curves_err_pct: dict[int, np.ndarray] = {}
    curves_mean_pct: dict[int, np.ndarray] = {}
    curves_mean_abs: dict[int, np.ndarray] = {}
    curves_max_abs: dict[int, np.ndarray] = {}

    times: dict[int, dict[str, float]] = {}

    for alfabeto in alfabetos:
        # ===========================
        # Estatísticas de erro
        # ===========================
        error_count = np.zeros(n + 1, dtype=np.int32)
        error_sum_percent = np.zeros(n + 1, dtype=np.float64)
        valid_count = np.zeros(n + 1, dtype=np.int32)

        abs_error_sum = np.zeros(n + 1, dtype=np.float64)
        abs_error_max = np.zeros(n + 1, dtype=np.int32)

        # ===========================
        # Estatísticas de tempo
        # ===========================
        time_jbm = []
        time_rad = []

        for _ in range(qtd_strings):
            raw = rng.integers(alfabeto, size=size, endpoint=False)
            str_array = _binarize_from_alphabet(raw, alfabeto)

            T_jbm = np.zeros(n + 1, dtype=np.int32)
            T_rad = np.zeros(n + 1, dtype=np.int32)

            # -------- JBM2017 --------
            t0 = time.perf_counter()
            jumbled_matching_2017(str_array, T_jbm)
            t1 = time.perf_counter()
            time_jbm.append(t1 - t0)

            # -------- RADIX --------
            r_size = size
            t0 = time.perf_counter()
            while r_size >= 5:
                sub = max_ones_substring(str_array, r_size)
                if sub is None:
                    break
                radix_algorithm(sub, T_rad)
                r_size -= int(np.sqrt(r_size))
            t1 = time.perf_counter()
            time_rad.append(t1 - t0)

            # -------- Comparação --------
            for L in range(1, n + 1):
                if T_jbm[L] > 0:
                    valid_count[L] += 1

                    abs_err = abs(int(T_rad[L]) - int(T_jbm[L]))
                    abs_error_sum[L] += abs_err
                    if abs_err > abs_error_max[L]:
                        abs_error_max[L] = abs_err

                    if T_rad[L] != T_jbm[L]:
                        error_count[L] += 1
                        error_sum_percent[L] += abs_err / T_jbm[L]

        # ===========================
        # Curvas finais por alfabeto
        # ===========================
        nz = valid_count > 0

        error_percent = np.zeros(n + 1, dtype=np.float64)
        error_percent[nz] = (error_count[nz] / valid_count[nz]) * 100.0

        mean_abs_error_percent = np.zeros(n + 1, dtype=np.float64)
        nz_err = error_count > 0
        mean_abs_error_percent[nz_err] = (error_sum_percent[nz_err] / error_count[nz_err]) * 100.0

        mean_abs_err = np.zeros(n + 1, dtype=np.float64)
        mean_abs_err[nz] = abs_error_sum[nz] / valid_count[nz]

        curves_err_pct[alfabeto] = error_percent
        curves_mean_pct[alfabeto] = mean_abs_error_percent
        curves_mean_abs[alfabeto] = mean_abs_err
        curves_max_abs[alfabeto] = abs_error_max.copy()

        # ===========================
        # Tempos
        # ===========================
        tj = np.array(time_jbm, dtype=np.float64)
        tr = np.array(time_rad, dtype=np.float64)
        times[alfabeto] = {
            "jbm_min": float(tj.min()),
            "jbm_mean": float(tj.mean()),
            "jbm_max": float(tj.max()),
            "rad_min": float(tr.min()),
            "rad_mean": float(tr.mean()),
            "rad_max": float(tr.max()),
        }

    # ============================================================
    # Visualizações (substituem os 4 gráficos com 4 linhas)
    # ============================================================

    if make_small_multiples:
        plot_small_multiples(
            curves_err_pct,
            alfabetos=alfabetos,
            xlabel="Tamanho da janela (L)",
            ylabel="Erros (%)",
            title="Percentual de janelas incorretas por tamanho (pequenos múltiplos)",
            sharey=True
        )

        plot_small_multiples(
            curves_mean_pct,
            alfabetos=alfabetos,
            xlabel="Tamanho da janela (L)",
            ylabel="Diferença percentual média (%)",
            title="Diferença percentual média por janela (quando erra) (pequenos múltiplos)",
            sharey=True
        )

        plot_small_multiples(
            curves_mean_abs,
            alfabetos=alfabetos,
            xlabel="Tamanho da janela (L)",
            ylabel="Diferença absoluta média |Trad - Tjbm|",
            title="Diferença absoluta média por janela (inclui acertos) (pequenos múltiplos)",
            sharey=True
        )

        plot_small_multiples(
            curves_max_abs,
            alfabetos=alfabetos,
            xlabel="Tamanho da janela (L)",
            ylabel="Diferença absoluta máxima |Trad - Tjbm|",
            title="Diferença absoluta máxima por janela (pequenos múltiplos)",
            sharey=True
        )

    if make_heatmaps:
        plot_heatmap(
            curves_err_pct,
            alfabetos=alfabetos,
            xlabel="Tamanho da janela (L)",
            cbar_label="Erros (%)",
            title="Heatmap: % de erro por janela"
        )

        plot_heatmap(
            curves_mean_pct,
            alfabetos=alfabetos,
            xlabel="Tamanho da janela (L)",
            cbar_label="Diferença percentual média (%)",
            title="Heatmap: diferença percentual média (quando erra)"
        )

        plot_heatmap(
            curves_mean_abs,
            alfabetos=alfabetos,
            xlabel="Tamanho da janela (L)",
            cbar_label="Diferença absoluta média",
            title="Heatmap: diferença absoluta média |Trad - Tjbm|"
        )

        plot_heatmap(
            curves_max_abs,
            alfabetos=alfabetos,
            xlabel="Tamanho da janela (L)",
            cbar_label="Diferença absoluta máxima",
            title="Heatmap: diferença absoluta máxima |Trad - Tjbm|"
        )

    # ============================================================
    # Estatísticas de tempo (console), por alfabeto
    # ============================================================
    print("\n===== ESTATÍSTICAS DE TEMPO (segundos), por alfabeto =====")
    for a in alfabetos:
        t = times[a]
        print(f"\nAlfabeto |Σ|={a}")
        print("  JBM2017:")
        print(f"    mínimo : {t['jbm_min']:.6f}")
        print(f"    médio  : {t['jbm_mean']:.6f}")
        print(f"    máximo : {t['jbm_max']:.6f}")
        print("  RADIX:")
        print(f"    mínimo : {t['rad_min']:.6f}")
        print(f"    médio  : {t['rad_mean']:.6f}")
        print(f"    máximo : {t['rad_max']:.6f}")


# ============================================================
# Execução
# ============================================================

run_experiment_multi_alphabets(
    qtd_strings=1000,
    size=5000,
    alfabetos=(2, 4, 8, 16),
    seed=651981,
    make_heatmaps=True,
    make_small_multiples=False
)