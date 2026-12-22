import { useState } from 'react';
import {
    Verdict,
    WeightBreakdown,
    EvidenceBreakdown,
    VerdictExplanation,
} from '../types';

interface Props {
    verdict: Verdict;
    weightBreakdown: WeightBreakdown;
    requestId: string;
}

type DetailPanel = 'coolant' | 'evidence' | null;

export default function VerdictCard({
    verdict,
    weightBreakdown,
    requestId,
}: Props) {
    const isReal = verdict.verdict_binary === 'REAL';
    const isNei = verdict.verdict_binary === 'NEI';
    const verdictColor = isReal
        ? 'text-green-600'
        : isNei
          ? 'text-yellow-600'
          : 'text-red-600';
    const gaugeColor = isReal
        ? 'bg-green-500'
        : isNei
          ? 'bg-yellow-400'
          : 'bg-red-500';
    const confidencePct = Math.round(verdict.confidence * 100);
    const [openPanel, setOpenPanel] = useState<DetailPanel>(null);

    const toggle = (panel: DetailPanel) =>
        setOpenPanel(prev => (prev === panel ? null : panel));

    return (
        <section
            aria-labelledby="verdict-heading"
            className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm sm:p-7"
        >
            <h2
                id="verdict-heading"
                className="text-lg font-semibold text-slate-900"
            >
                Kết quả phân tích
            </h2>

            {/* Label + confidence */}
            <div className="mt-5 flex flex-wrap items-end gap-x-4 gap-y-2">
                <span
                    className={`text-4xl font-bold tracking-tight ${verdictColor}`}
                >
                    {verdict.verdict_label_vi}
                </span>
                <span className="rounded-md bg-slate-100 px-2 py-1 text-xs font-semibold text-slate-600">
                    {verdict.label}
                </span>
                <span className="ml-auto text-sm font-semibold text-slate-700">
                    {confidencePct}% tin cậy
                </span>
            </div>

            {/* Confidence gauge */}
            <div
                role="meter"
                aria-label="Mức độ tin cậy của hệ thống"
                aria-valuenow={confidencePct}
                aria-valuemin={0}
                aria-valuemax={100}
                className="mt-4 h-2.5 w-full overflow-hidden rounded-full bg-slate-200"
            >
                <div
                    className={`h-full rounded-full transition-all ${gaugeColor}`}
                    style={{ width: `${confidencePct}%` }}
                />
            </div>
            <p className="mt-2 text-xs leading-5 text-slate-500">
                Mức tin cậy tổng hợp từ các tín hiệu phân tích, không phải xác
                suất chính xác tuyệt đối.
            </p>

            {/* 30/30/40 weight breakdown bar — click segment to expand details */}
            <div className="mt-6 border-t border-slate-200 pt-5">
                <div className="text-sm font-medium text-gray-700 mb-2">
                    Phân bổ trọng số{' '}
                    <span className="text-gray-400 font-normal text-xs">
                        (nhấn vào từng cột để xem chi tiết)
                    </span>
                </div>
                <div className="flex rounded-lg h-10">
                    <button
                        type="button"
                        aria-expanded={openPanel === 'coolant'}
                        aria-controls="coolant-detail"
                        onClick={() => toggle('coolant')}
                        className={`group relative bg-teal-400 flex flex-col items-center justify-center text-white text-xs font-medium leading-tight cursor-pointer transition-opacity ${
                            openPanel === 'coolant'
                                ? 'ring-2 ring-teal-600 ring-offset-1'
                                : ''
                        }`}
                        style={{ flex: weightBreakdown.coolant }}
                    >
                        <span>
                            COOLANT {Math.round(weightBreakdown.coolant * 100)}%
                        </span>
                        {weightBreakdown.coolant_label && (
                            <span className="text-teal-100 text-[10px]">
                                {weightBreakdown.coolant_label}
                            </span>
                        )}
                    </button>
                    <button
                        type="button"
                        aria-expanded={openPanel === 'evidence'}
                        aria-controls="evidence-detail"
                        onClick={() => toggle('evidence')}
                        className={`group relative bg-amber-400 flex items-center justify-center text-white text-xs font-medium cursor-pointer last:rounded-r-lg transition-opacity ${
                            openPanel === 'evidence'
                                ? 'ring-2 ring-amber-600 ring-offset-1'
                                : ''
                        }`}
                        style={{ flex: weightBreakdown.evidence }}
                    >
                        Bằng chứng {Math.round(weightBreakdown.evidence * 100)}%
                    </button>
                </div>
                <p className="text-[11px] text-gray-400 mt-1">
                    Điểm cuối = 0.30 × COOLANT + 0.15 × Bằng chứng + 0.50 ×
                    Tranh luận (dựa trên bằng chứng)
                </p>

                {/* ── Detail panels ──────────────────────────────────────────── */}
                {openPanel === 'coolant' && (
                    <div id="coolant-detail">
                        <CoolantDetail
                            confidence={weightBreakdown.coolant}
                            label={weightBreakdown.coolant_label}
                            probabilities={
                                weightBreakdown.coolant_probabilities
                            }
                            similarity={weightBreakdown.coolant_similarity}
                            ambiguity={weightBreakdown.coolant_ambiguity}
                            attention={weightBreakdown.coolant_attention}
                        />
                    </div>
                )}
                {openPanel === 'evidence' && (
                    <div id="evidence-detail">
                        <EvidenceDetail
                            credScore={weightBreakdown.evidence}
                            breakdown={weightBreakdown.evidence_breakdown}
                        />
                    </div>
                )}
            </div>

            {/* Rationale */}
            <div className="mb-5 border-t border-slate-200 pt-5">
                <h3 className="mb-2 text-sm font-semibold text-slate-800">
                    Giải thích
                </h3>
                <p className="whitespace-pre-line text-sm leading-7 text-slate-700">
                    {verdict.rationale}
                </p>
                {verdict.recommendation && (
                    <p className="mt-4 rounded-lg bg-blue-50 p-3 text-sm leading-6 text-blue-900">
                        <span className="font-semibold">Khuyến nghị: </span>
                        {verdict.recommendation}
                    </p>
                )}
            </div>

            {/* Tại sao? — structured explanation */}
            {verdict.explanation && (
                <ExplanationSection
                    explanation={verdict.explanation}
                    modelDetail={verdict.model_detail}
                />
            )}

            {/* Citations */}
            {verdict.citations.length > 0 && (
                <div className="mb-4">
                    <div className="text-sm font-medium text-gray-700 mb-1">
                        Nguồn tham khảo
                    </div>
                    <ul className="list-disc list-inside space-y-1">
                        {verdict.citations.map((url, i) => (
                            <li key={i}>
                                <a
                                    href={url}
                                    target="_blank"
                                    rel="noreferrer"
                                    className="break-all text-sm leading-6 text-blue-700 underline decoration-blue-300 underline-offset-2 hover:text-blue-900"
                                >
                                    {url}
                                </a>
                            </li>
                        ))}
                    </ul>
                </div>
            )}

            {/* Download buttons (DEMO-03) */}
            <div className="flex gap-3 flex-wrap">
                <a
                    href={`http://localhost:8000/api/download/debate/${requestId}`}
                    download
                    className="bg-gray-100 hover:bg-gray-200 text-gray-700 px-4 py-2 rounded-lg text-sm font-medium transition-colors"
                >
                    Tải bản ghi tranh luận
                </a>
                <a
                    href={`http://localhost:8000/api/download/verdict/${requestId}`}
                    download
                    className="bg-gray-100 hover:bg-gray-200 text-gray-700 px-4 py-2 rounded-lg text-sm font-medium transition-colors"
                >
                    Tải bản phán quyết
                </a>
            </div>
        </section>
    );
}

// ── Explanation section ──────────────────────────────────────────────────────

function ExplanationSection({
    explanation,
    modelDetail,
}: {
    explanation: VerdictExplanation;
    modelDetail?: Verdict['model_detail'];
}) {
    const [open, setOpen] = useState(false);
    const bd = explanation.confidence_breakdown;

    return (
        <div className="mb-4 border border-gray-200 rounded-lg overflow-hidden">
            <button
                type="button"
                onClick={() => setOpen(o => !o)}
                aria-expanded={open}
                className="flex min-h-11 w-full items-center justify-between px-4 py-3 bg-slate-50 text-left text-sm font-medium text-slate-700 transition-colors hover:bg-slate-100 focus:outline-none focus:ring-2 focus:ring-inset focus:ring-blue-500"
            >
                <span>🔍 Tại sao phán quyết này?</span>
                <span className="text-gray-400">{open ? '▲' : '▼'}</span>
            </button>

            {open && (
                <div className="px-4 py-4 space-y-4 text-sm text-gray-700">
                    {/* Model outputs */}
                    <div>
                        <div className="font-semibold text-gray-800 mb-1">
                            📊 Kết quả mô hình
                        </div>
                        {modelDetail && Object.keys(modelDetail).length > 0 ? (
                            <div className="space-y-2">
                                {Object.entries(modelDetail).map(
                                    ([name, m]) => (
                                        <div
                                            key={name}
                                            className="bg-gray-50 rounded-lg p-3"
                                        >
                                            <div className="flex items-center gap-2 mb-1">
                                                <span className="font-medium uppercase text-xs text-gray-500">
                                                    {name}
                                                </span>
                                                <span
                                                    className={`text-xs font-bold px-2 py-0.5 rounded-full ${
                                                        m.label ===
                                                            'SUPPORTED' ||
                                                        m.label === 'REAL'
                                                            ? 'bg-green-100 text-green-700'
                                                            : m.label === 'NEI'
                                                              ? 'bg-yellow-100 text-yellow-700'
                                                              : 'bg-red-100 text-red-700'
                                                    }`}
                                                >
                                                    {m.label}
                                                </span>
                                                <span className="text-gray-400 text-xs ml-auto">
                                                    {Math.round(
                                                        m.confidence * 100
                                                    )}
                                                    %
                                                </span>
                                            </div>
                                            {m.probabilities && (
                                                <div className="space-y-1">
                                                    {Object.entries(
                                                        m.probabilities
                                                    )
                                                        .sort(
                                                            ([, a], [, b]) =>
                                                                b - a
                                                        )
                                                        .map(([lbl, prob]) => (
                                                            <div
                                                                key={lbl}
                                                                className="flex items-center gap-2"
                                                            >
                                                                <span className="w-24 text-xs text-gray-500">
                                                                    {lbl}
                                                                </span>
                                                                <div className="flex-1 bg-gray-200 rounded-full h-2">
                                                                    <div
                                                                        className="bg-blue-400 h-2 rounded-full"
                                                                        style={{
                                                                            width: `${prob * 100}%`,
                                                                        }}
                                                                    />
                                                                </div>
                                                                <span className="text-xs text-gray-500 w-10 text-right">
                                                                    {(
                                                                        prob *
                                                                        100
                                                                    ).toFixed(
                                                                        1
                                                                    )}
                                                                    %
                                                                </span>
                                                            </div>
                                                        ))}
                                                </div>
                                            )}
                                        </div>
                                    )
                                )}
                            </div>
                        ) : (
                            <p className="text-gray-500 text-xs">
                                {explanation.model_summary}
                            </p>
                        )}
                    </div>

                    {/* Debate winner */}
                    {explanation.debate_winner &&
                        explanation.debate_winner !== 'none' &&
                        explanation.debate_winner !== 'unknown' && (
                            <div>
                                <div className="font-semibold text-gray-800 mb-1">
                                    ⚖️ Kết quả tranh luận
                                </div>
                                <p className="text-gray-600">
                                    Bên thắng:{' '}
                                    <span
                                        className={`font-medium ${
                                            explanation.debate_winner ===
                                            'real_advocate'
                                                ? 'text-blue-600'
                                                : 'text-orange-600'
                                        }`}
                                    >
                                        {explanation.debate_winner ===
                                        'real_advocate'
                                            ? 'Bảo vệ (THẬT)'
                                            : 'Phản biện (GIẢ)'}
                                    </span>
                                </p>
                            </div>
                        )}

                    {/* Evidence summary */}
                    {explanation.evidence_summary && (
                        <div>
                            <div className="font-semibold text-gray-800 mb-1">
                                📰 Tóm tắt bằng chứng
                            </div>
                            <p className="text-gray-600">
                                {explanation.evidence_summary}
                            </p>
                        </div>
                    )}

                    {/* Confidence breakdown */}
                    {bd && (
                        <div>
                            <div className="font-semibold text-gray-800 mb-2">
                                🧮 Đóng góp vào điểm tin cậy
                            </div>
                            <div className="space-y-1">
                                {[
                                    {
                                        label: 'COOLANT',
                                        value: bd.coolant,
                                        color: 'bg-teal-400',
                                    },
                                    {
                                        label: 'Bằng chứng',
                                        value: bd.evidence,
                                        color: 'bg-amber-400',
                                    },
                                    {
                                        label: 'Tranh luận',
                                        value: bd.debate,
                                        color: 'bg-blue-400',
                                    },
                                ].map(({ label, value, color }) => (
                                    <div
                                        key={label}
                                        className="flex items-center gap-2"
                                    >
                                        <span className="w-24 text-xs text-gray-500">
                                            {label}
                                        </span>
                                        <div className="flex-1 bg-gray-200 rounded-full h-2">
                                            <div
                                                className={`${color} h-2 rounded-full`}
                                                style={{
                                                    width: `${Math.min(value * 100, 100)}%`,
                                                }}
                                            />
                                        </div>
                                        <span className="text-xs text-gray-500 w-10 text-right">
                                            {(value * 100).toFixed(0)}%
                                        </span>
                                    </div>
                                ))}
                            </div>
                        </div>
                    )}
                </div>
            )}
        </div>
    );
}

// ── Detail sub-components ───────────────────────────────────────────────────

function CoolantDetail({
    confidence,
    label,
    probabilities,
    similarity,
    ambiguity,
    attention,
}: {
    confidence: number;
    label?: string | null;
    probabilities?: Record<string, number> | null;
    similarity?: number | null;
    ambiguity?: number | null;
    attention?: { text: number; image: number; cross: number } | null;
}) {
    const THRESHOLD = 0.25;
    // map cosine similarity [-1, 1] -> [0, 100]%
    const pos = (v: number) =>
        `${Math.max(0, Math.min(100, ((v + 1) / 2) * 100))}%`;
    return (
        <div className="mt-3 bg-teal-50 border border-teal-200 rounded-lg p-4 text-sm">
            <div className="font-medium text-teal-800 mb-2">
                COOLANT — chi tiết điểm {Math.round(confidence * 100)}%
            </div>
            <p className="text-gray-600 mb-3">
                COOLANT là mô hình đa phương thức duy nhất nhìn vào{' '}
                <b>hình ảnh</b>: nó đo ảnh có khớp với nội dung claim hay không.
                Tin giả thường dùng ảnh cũ/ghép/sai ngữ cảnh — nguồn văn bản
                không thấy được điều này. Kết quả được đưa vào cả{' '}
                <b>tranh luận</b> (phe REAL/FAKE dùng làm lập luận) lẫn điểm
                cuối.
            </p>

            {similarity != null && (
                <div className="mb-3">
                    <div className="text-xs font-medium text-gray-500 mb-1">
                        Độ khớp text–ảnh (cosine similarity):{' '}
                        <span className="text-teal-700">
                            {similarity.toFixed(2)}
                        </span>
                    </div>
                    <div className="relative h-4 rounded-full bg-gradient-to-r from-red-300 via-gray-200 to-green-300">
                        <div
                            className="absolute top-0 h-4 w-0.5 bg-gray-700"
                            style={{ left: pos(THRESHOLD) }}
                            title={`Ngưỡng ${THRESHOLD}`}
                        />
                        <div
                            className="absolute -top-1 h-6 w-2 rounded bg-teal-700"
                            style={{ left: pos(similarity) }}
                        />
                    </div>
                    <div className="flex justify-between text-[10px] text-gray-400 mt-1">
                        <span>-1 (ngược nghĩa)</span>
                        <span>vạch đen = ngưỡng {THRESHOLD}</span>
                        <span>+1 (khớp)</span>
                    </div>
                </div>
            )}

            {probabilities && (
                <div className="space-y-2 mb-3">
                    <div className="text-xs font-medium text-gray-500">
                        Khả năng ảnh khớp (REAL) / không khớp (FAKE):
                    </div>
                    {Object.entries(probabilities)
                        .sort(([, a], [, b]) => b - a)
                        .map(([lbl, prob]) => (
                            <div key={lbl} className="flex items-center gap-2">
                                <span
                                    className={`w-20 text-xs font-medium ${
                                        lbl === label
                                            ? 'text-teal-700'
                                            : 'text-gray-500'
                                    }`}
                                >
                                    {lbl}
                                    {lbl === label && ' ✓'}
                                </span>
                                <div className="flex-1 bg-teal-100 rounded-full h-4 overflow-hidden">
                                    <div
                                        className="bg-teal-500 h-4 rounded-full"
                                        style={{ width: `${prob * 100}%` }}
                                    />
                                </div>
                                <span className="text-xs text-gray-600 w-12 text-right">
                                    {(prob * 100).toFixed(1)}%
                                </span>
                            </div>
                        ))}
                </div>
            )}

            {ambiguity != null && (
                <div className="text-xs text-gray-600 mb-2">
                    Độ mơ hồ cross-modal: <b>{ambiguity.toFixed(2)}</b>{' '}
                    {ambiguity > 0.6
                        ? '(cao — model không chắc, nên cẩn trọng)'
                        : '(thấp — model khá tự tin)'}
                </div>
            )}

            {attention && (
                <div className="space-y-1 mb-2">
                    <div className="text-xs font-medium text-gray-500">
                        Model chú ý vào:
                    </div>
                    {(['text', 'image', 'cross'] as const).map(k => (
                        <div key={k} className="flex items-center gap-2">
                            <span className="w-14 text-xs text-gray-500">
                                {k === 'text'
                                    ? 'Văn bản'
                                    : k === 'image'
                                      ? 'Hình ảnh'
                                      : 'Tương tác'}
                            </span>
                            <div className="flex-1 bg-teal-100 rounded-full h-2 overflow-hidden">
                                <div
                                    className="bg-teal-600 h-2 rounded-full"
                                    style={{ width: `${attention[k] * 100}%` }}
                                />
                            </div>
                            <span className="text-xs text-gray-600 w-10 text-right">
                                {(attention[k] * 100).toFixed(0)}%
                            </span>
                        </div>
                    ))}
                </div>
            )}

            <p className="text-xs text-gray-400 mt-3">
                Nhãn REAL khi similarity ≥ {THRESHOLD}, ngược lại FAKE · Đóng
                góp 30% vào điểm cuối và là vũ khí lập luận cho cả hai phe trong
                tranh luận.
            </p>
        </div>
    );
}

function EvidenceDetail({
    credScore,
    breakdown,
}: {
    credScore: number;
    breakdown?: EvidenceBreakdown | null;
}) {
    if (!breakdown) {
        return (
            <div className="mt-3 bg-amber-50 border border-amber-200 rounded-lg p-4 text-sm text-amber-800">
                Không có dữ liệu chi tiết.
            </div>
        );
    }
    const tierPct = Math.round(breakdown.tier_score * 100);
    const countPct = Math.round(breakdown.count_score * 100);
    const consPct = Math.round(breakdown.consistency_score * 100);
    const credPct = Math.round(credScore * 100);

    return (
        <div className="mt-3 bg-amber-50 border border-amber-200 rounded-lg p-4 text-sm">
            <div className="font-medium text-amber-800 mb-2">
                Bằng chứng — chi tiết điểm {credPct}%
            </div>
            <p className="text-gray-600 mb-3">
                Điểm uy tín ={' '}
                <code className="bg-amber-100 px-1 rounded">
                    0.40 × tier + 0.30 × count + 0.30 × consistency
                </code>
            </p>

            <div className="space-y-3">
                {/* Tier score */}
                <div>
                    <div className="flex justify-between text-xs mb-1">
                        <span className="font-medium text-gray-600">
                            Tier score (tỷ lệ nguồn tin cậy)
                        </span>
                        <span className="text-gray-500">{tierPct}%</span>
                    </div>
                    <div className="bg-amber-100 rounded-full h-3 overflow-hidden">
                        <div
                            className="bg-amber-500 h-3 rounded-full"
                            style={{ width: `${tierPct}%` }}
                        />
                    </div>
                    <p className="text-[11px] text-gray-400 mt-1">
                        {breakdown.trusted_count} / {breakdown.total_real} nguồn
                        ủng hộ đến từ domain tin cậy (vnexpress, thanhnien,
                        tuoitre, dantri)
                    </p>
                </div>

                {/* Count score */}
                <div>
                    <div className="flex justify-between text-xs mb-1">
                        <span className="font-medium text-gray-600">
                            Count score (số lượng bằng chứng)
                        </span>
                        <span className="text-gray-500">{countPct}%</span>
                    </div>
                    <div className="bg-amber-100 rounded-full h-3 overflow-hidden">
                        <div
                            className="bg-amber-500 h-3 rounded-full"
                            style={{ width: `${countPct}%` }}
                        />
                    </div>
                    <p className="text-[11px] text-gray-400 mt-1">
                        {breakdown.total_evidence} bằng chứng (
                        {breakdown.total_real} ủng hộ + {breakdown.total_fake}{' '}
                        phản bác) · bão hòa ở 5 nguồn
                    </p>
                </div>

                {/* Consistency score */}
                <div>
                    <div className="flex justify-between text-xs mb-1">
                        <span className="font-medium text-gray-600">
                            Consistency score (mức độ nhất quán)
                        </span>
                        <span className="text-gray-500">{consPct}%</span>
                    </div>
                    <div className="bg-amber-100 rounded-full h-3 overflow-hidden">
                        <div
                            className="bg-amber-500 h-3 rounded-full"
                            style={{ width: `${consPct}%` }}
                        />
                    </div>
                    <p className="text-[11px] text-gray-400 mt-1">
                        Trung bình cosine similarity giữa embedding bằng chứng
                        và embedding claim (sentence-transformers), floor 0.1
                    </p>
                </div>

                {/* Final calc */}
                <div className="pt-2 border-t border-amber-200">
                    <div className="flex justify-between text-xs">
                        <span className="font-medium text-amber-700">
                            Điểm uy tín tổng hợp
                        </span>
                        <span className="font-bold text-amber-700">
                            {credPct}%
                        </span>
                    </div>
                    <p className="text-[11px] text-gray-400 mt-1">
                        = 0.40 × {tierPct}% + 0.30 × {countPct}% + 0.30 ×{' '}
                        {consPct}% = {credPct}% · Đóng góp 40% vào điểm cuối
                    </p>
                </div>
            </div>
        </div>
    );
}
