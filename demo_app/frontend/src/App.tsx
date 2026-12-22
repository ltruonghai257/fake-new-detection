import { useState, useEffect, useRef } from 'react';
import StageIndicator from './components/StageIndicator';
import DebateTranscript from './components/DebateTranscript';
import VerdictCard from './components/VerdictCard';
import EvidencePanel from './components/EvidencePanel';
import type {
    Verdict,
    WeightBreakdown,
    Evidence,
    DebateTurn,
    StageName,
} from './types';
export { STAGES, STAGE_LABELS } from './types';
export type {
    StageName,
    Verdict,
    WeightBreakdown,
    Evidence,
    DebateTurn,
    ArgumentScore,
    EvidenceBreakdown,
    VerdictExplanation,
} from './types';
import { STAGES } from './types';

// ── App ───────────────────────────────────────────────────────────────────────

export default function App() {
    // Form state
    const [statement, setStatement] = useState('');
    const [imageUrl, setImageUrl] = useState('');
    const [imageFile, setImageFile] = useState<File | null>(null);
    const [imagePreview, setImagePreview] = useState<string | null>(null);
    const [useCoolant, setUseCoolant] = useState(true);
    const [useEvidence, setUseEvidence] = useState(true);

    // Load image preview when URL changes (real-time, debounced)
    useEffect(() => {
        const timer = setTimeout(() => {
            if (imageUrl.trim()) {
                setImagePreview(imageUrl.trim());
            } else {
                setImagePreview(null);
            }
        }, 300); // 300ms debounce to avoid flickering while typing
        return () => clearTimeout(timer);
    }, [imageUrl]);

    // Load preview when file selected
    const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
        const file = e.target.files?.[0] ?? null;
        setImageFile(file);
        if (file) {
            const reader = new FileReader();
            reader.onload = () => setImagePreview(reader.result as string);
            reader.readAsDataURL(file);
        } else {
            setImagePreview(null);
        }
    };

    // Analysis state
    const [requestId, setRequestId] = useState<string | null>(null);
    const [isStreaming, setIsStreaming] = useState(false);
    const [isError, setIsError] = useState(false);

    // Pipeline stage state (D-09)
    const [currentStage, setCurrentStage] = useState<StageName | null>(null);
    const [completedStages, setCompletedStages] = useState<StageName[]>([]);

    // Debate transcript state
    const [allTurns, setAllTurns] = useState<DebateTurn[]>([]);
    const [currentTurnAgent, setCurrentTurnAgent] = useState<string | null>(
        null
    );
    const currentTurnTextRef = useRef('');
    const [currentTurnText, setCurrentTurnText] = useState('');

    // Debate convergence state
    const [debateConverged, setDebateConverged] = useState(false);
    const [debateAgreedVerdict, setDebateAgreedVerdict] = useState<
        string | null
    >(null);

    // Model verification results (COOLANT) — shown as they arrive
    const [modelResults, setModelResults] = useState<
        Array<{
            model: string;
            label: string;
            confidence: number;
            probabilities: Record<string, number>;
        }>
    >([]);

    // Verdict + evidence state (revealed together at verdict event, D-05/D-07)
    const [verdict, setVerdict] = useState<Verdict | null>(null);
    const [weightBreakdown, setWeightBreakdown] =
        useState<WeightBreakdown | null>(null);
    const [evidenceReal, setEvidenceReal] = useState<Evidence[]>([]);
    const [evidenceFake, setEvidenceFake] = useState<Evidence[]>([]);
    const [showEvidence, setShowEvidence] = useState(false);
    const [showBadges, setShowBadges] = useState(false);
    const [stageLogs, setStageLogs] = useState<
        { stage: string; message: string }[]
    >([]);

    // SSE: StrictMode-safe EventSource lifecycle (DEMO-04)
    useEffect(() => {
        if (!requestId) return;

        const es = new EventSource(
            `http://localhost:8000/api/stream/${requestId}`
        );
        setIsStreaming(true);

        es.addEventListener('stage_start', e => {
            const data = JSON.parse(e.data) as { type: string; name: string };
            const name = data.name as StageName;
            setCurrentStage(name);
            setCompletedStages(prev =>
                prev.includes(name) ? prev : [...prev, name]
            );
        });

        es.addEventListener('stage_log', e => {
            const data = JSON.parse(e.data) as {
                type: string;
                stage: string;
                message: string;
            };
            setStageLogs(prev => [
                ...prev,
                { stage: data.stage, message: data.message },
            ]);
        });

        es.addEventListener('model_results', e => {
            const data = JSON.parse(e.data) as {
                type: string;
                results: Array<{
                    model: string;
                    label: string;
                    confidence: number;
                    probabilities: Record<string, number>;
                }>;
            };
            setModelResults(data.results);
        });

        es.addEventListener('turn_start', e => {
            const data = JSON.parse(e.data) as {
                type: string;
                agent: string;
                round: number;
            };
            setCurrentTurnAgent(data.agent);
            currentTurnTextRef.current = '';
            setCurrentTurnText('');
        });

        es.addEventListener('chunk', e => {
            const data = JSON.parse(e.data) as { type: string; text: string };
            currentTurnTextRef.current += data.text;
            setCurrentTurnText(currentTurnTextRef.current);
        });

        es.addEventListener('turn_end', e => {
            const data = JSON.parse(e.data) as {
                type: string;
                agent: string;
                round: number;
                verdict?: string | null;
                confidence?: number | null;
                concession?: string | null;
            };
            const finalText = currentTurnTextRef.current;
            setAllTurns(prev => [
                ...prev,
                {
                    agent: data.agent as 'real_advocate' | 'fake_advocate',
                    round: data.round,
                    text: finalText,
                    timestamp: new Date().toISOString(),
                    verdict: (data.verdict as 'REAL' | 'FAKE') ?? null,
                    confidence: data.confidence ?? null,
                    concession: data.concession ?? null,
                },
            ]);
            setCurrentTurnAgent(null);
            currentTurnTextRef.current = '';
            setCurrentTurnText('');
        });

        es.addEventListener('debate_converged', e => {
            const data = JSON.parse(e.data) as {
                type: string;
                agreed_verdict: string | null;
            };
            setDebateConverged(true);
            setDebateAgreedVerdict(data.agreed_verdict);
        });

        es.addEventListener('verdict', e => {
            const data = JSON.parse(e.data) as {
                type: string;
                verdict: Verdict;
                weight_breakdown: WeightBreakdown;
                evidence_real: Evidence[];
                evidence_fake: Evidence[];
                debate_turns: DebateTurn[];
            };
            setVerdict(data.verdict);
            setWeightBreakdown(data.weight_breakdown);
            setEvidenceReal(data.evidence_real ?? []);
            setEvidenceFake(data.evidence_fake ?? []);
            setShowEvidence(true); // D-05
            setShowBadges(true); // D-07
            setIsStreaming(false);
            es.close();
        });

        es.onerror = () => {
            setIsError(true);
            setIsStreaming(false);
            es.close();
        };

        return () => es.close(); // StrictMode cleanup (DEMO-04)
    }, [requestId]);

    const handleSubmit = async () => {
        if (!statement.trim()) return;
        // Reset state for new analysis
        setIsError(false);
        setCurrentStage(null);
        setCompletedStages([]);
        setAllTurns([]);
        setCurrentTurnAgent(null);
        currentTurnTextRef.current = '';
        setCurrentTurnText('');
        setVerdict(null);
        setWeightBreakdown(null);
        setEvidenceReal([]);
        setEvidenceFake([]);
        setShowEvidence(false);
        setShowBadges(false);
        setStageLogs([]);
        setDebateConverged(false);
        setDebateAgreedVerdict(null);
        setModelResults([]);

        const fd = new FormData();
        fd.append('statement', statement);
        if (imageUrl.trim()) fd.append('image_url', imageUrl.trim());
        if (imageFile) fd.append('image_file', imageFile);
        fd.append('use_coolant', useCoolant ? 'true' : 'false');
        fd.append('use_evidence', useEvidence ? 'true' : 'false');

        try {
            const res = await fetch('http://localhost:8000/api/analyze', {
                method: 'POST',
                body: fd,
            });
            if (!res.ok) throw new Error(`HTTP ${res.status}`);
            const json = (await res.json()) as { request_id: string };
            setRequestId(json.request_id);
        } catch {
            setIsError(true);
        }
    };

    const handleRetry = () => {
        setIsError(false);
        setRequestId(null);
    };

    return (
        <div className="min-h-screen bg-slate-100 px-4 py-8 sm:px-6 sm:py-12">
            <div className="mx-auto max-w-3xl">
                <header className="mb-8">
                    <div className="mb-3 flex h-11 w-11 items-center justify-center rounded-xl bg-blue-700 text-white shadow-sm">
                        <svg
                            aria-hidden="true"
                            viewBox="0 0 24 24"
                            fill="none"
                            stroke="currentColor"
                            strokeWidth="1.8"
                            className="h-6 w-6"
                        >
                            <path d="M12 3 4.5 6v5c0 4.6 3.1 8.2 7.5 10 4.4-1.8 7.5-5.4 7.5-10V6L12 3Z" />
                            <path
                                d="m9 12 2 2 4-4"
                                strokeLinecap="round"
                                strokeLinejoin="round"
                            />
                        </svg>
                    </div>
                    <h1 className="text-3xl font-bold tracking-tight text-slate-950 sm:text-4xl">
                        Kiểm tra tin giả
                    </h1>
                    <p className="mt-2 max-w-xl text-base leading-7 text-slate-600">
                        Đối chiếu thông tin với nguồn báo chí và mô hình phân
                        tích đa phương thức.
                    </p>
                </header>

                {/* Submission form */}
                <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm sm:p-7">
                    <label
                        htmlFor="statement"
                        className="block text-sm font-semibold text-slate-800"
                    >
                        Nội dung cần kiểm tra
                    </label>
                    <p
                        id="statement-hint"
                        className="mt-1 text-sm text-slate-500"
                    >
                        Nhập một tuyên bố cụ thể để bắt đầu phân tích.
                    </p>
                    <textarea
                        id="statement"
                        aria-describedby="statement-hint"
                        className="mt-3 mb-5 w-full resize-y rounded-lg border border-slate-300 bg-white p-3 leading-6 text-slate-900 placeholder:text-slate-500 focus:border-blue-600 focus:outline-none focus:ring-2 focus:ring-blue-100 disabled:bg-slate-50"
                        rows={4}
                        placeholder="Ví dụ: Vắc-xin COVID-19 gây ra bệnh tự kỷ..."
                        value={statement}
                        onChange={e => setStatement(e.target.value)}
                        disabled={isStreaming}
                    />
                    <label
                        htmlFor="image-url"
                        className="block text-sm font-semibold text-slate-800"
                    >
                        Hình ảnh liên quan{' '}
                        <span className="font-normal text-slate-500">
                            (tùy chọn)
                        </span>
                    </label>
                    <input
                        id="image-url"
                        type="url"
                        className="mt-3 w-full rounded-lg border border-slate-300 p-3 text-slate-900 placeholder:text-slate-500 focus:border-blue-600 focus:outline-none focus:ring-2 focus:ring-blue-100 disabled:bg-slate-50"
                        placeholder="https://..."
                        value={imageUrl}
                        onChange={e => setImageUrl(e.target.value)}
                        disabled={isStreaming}
                    />
                    <div className="my-3 text-center text-xs text-slate-500">
                        hoặc
                    </div>
                    <label
                        htmlFor="image-file"
                        className="flex min-h-11 cursor-pointer items-center justify-center rounded-lg border border-dashed border-slate-300 bg-slate-50 px-4 py-2 text-sm font-medium text-blue-800 transition-colors hover:border-blue-400 hover:bg-blue-50 focus-within:ring-2 focus-within:ring-blue-100"
                    >
                        Chọn ảnh từ thiết bị
                    </label>
                    <input
                        id="image-file"
                        type="file"
                        accept="image/*"
                        className="sr-only"
                        onChange={handleFileChange}
                        disabled={isStreaming}
                    />
                    {/* Image preview */}
                    {imagePreview && (
                        <div className="mt-4 overflow-hidden rounded-lg border border-slate-200 bg-slate-50">
                            <img
                                src={imagePreview}
                                alt="Ảnh được chọn để kiểm tra"
                                className="max-h-64 w-full object-contain"
                            />
                        </div>
                    )}
                    {/* Ablation toggles */}
                    <fieldset className="mt-6 border-t border-slate-200 pt-5">
                        <legend className="pr-3 text-sm font-semibold text-slate-800">
                            Phương pháp phân tích
                        </legend>
                        <div className="mt-2 flex flex-wrap gap-x-6 gap-y-3">
                            <label className="flex items-center gap-2 cursor-pointer select-none">
                                <input
                                    type="checkbox"
                                    checked={useCoolant}
                                    onChange={e =>
                                        setUseCoolant(e.target.checked)
                                    }
                                    disabled={isStreaming}
                                    className="h-4 w-4 accent-teal-600"
                                />
                                <span className="text-sm text-gray-700">
                                    COOLANT
                                </span>
                            </label>

                            <label className="flex items-center gap-2 cursor-pointer select-none">
                                <input
                                    type="checkbox"
                                    checked={useEvidence}
                                    onChange={e =>
                                        setUseEvidence(e.target.checked)
                                    }
                                    disabled={isStreaming}
                                    className="h-4 w-4 accent-amber-600"
                                />
                                <span className="text-sm text-gray-700">
                                    Bằng chứng
                                </span>
                            </label>
                            {!useCoolant && !useEvidence && (
                                <span className="text-xs text-amber-600">
                                    ⚠ Cần ít nhất 1 thành phần
                                </span>
                            )}
                        </div>
                    </fieldset>

                    <button
                        className="mt-6 flex min-h-11 w-full items-center justify-center rounded-lg bg-blue-700 px-6 py-2.5 font-semibold text-white shadow-sm transition-colors hover:bg-blue-800 focus:outline-none focus:ring-2 focus:ring-blue-600 focus:ring-offset-2 disabled:cursor-not-allowed disabled:bg-slate-300 sm:w-auto"
                        onClick={handleSubmit}
                        disabled={
                            isStreaming ||
                            !statement.trim() ||
                            (!useCoolant && !useEvidence)
                        }
                    >
                        {isStreaming ? 'Đang phân tích…' : 'Bắt đầu kiểm tra'}
                    </button>
                </div>

                {/* Error card */}
                {isError && (
                    <div
                        role="alert"
                        className="mt-6 flex flex-col gap-3 rounded-xl border border-red-200 bg-red-50 p-4 sm:flex-row sm:items-center sm:justify-between"
                    >
                        <div>
                            <p className="font-semibold text-red-800">
                                Không thể hoàn tất phân tích
                            </p>
                            <p className="mt-1 text-sm text-red-700">
                                Kiểm tra kết nối backend rồi gửi lại nội dung.
                            </p>
                        </div>
                        <button
                            className="min-h-10 shrink-0 rounded-lg bg-red-700 px-4 py-2 text-sm font-medium text-white hover:bg-red-800 focus:outline-none focus:ring-2 focus:ring-red-600 focus:ring-offset-2"
                            onClick={handleRetry}
                        >
                            Thử lại
                        </button>
                    </div>
                )}

                {/* Stage progress indicator (D-09) */}
                {currentStage && (
                    <div className="mt-6 rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
                        <StageIndicator
                            stages={STAGES}
                            currentStage={currentStage}
                            completedStages={completedStages}
                        />
                    </div>
                )}

                {/* Stage logs — running summary of what each step collected */}
                {stageLogs.length > 0 && (
                    <details className="mt-6 rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
                        <summary className="cursor-pointer text-sm font-semibold text-slate-700 focus:outline-none focus:ring-2 focus:ring-blue-500">
                            Nhật ký xử lý{' '}
                            <span className="font-normal text-slate-500">
                                ({stageLogs.length})
                            </span>
                        </summary>
                        <ul className="mt-4 space-y-3 text-sm leading-6 text-slate-600">
                            {stageLogs.map((log, i) => (
                                <li key={i}>
                                    <span className="mb-1 block text-xs font-medium uppercase tracking-wide text-slate-500">
                                        {log.stage}
                                    </span>
                                    <span>{log.message}</span>
                                </li>
                            ))}
                        </ul>
                    </details>
                )}

                {/* Model verification results (COOLANT) */}
                {modelResults.length > 0 && (
                    <div className="mt-6 rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
                        <h2 className="mb-3 text-base font-semibold text-slate-800">
                            Kết quả kiểm định mô hình
                        </h2>
                        <div className="flex flex-wrap gap-3">
                            {modelResults.map(r => {
                                const isReal = r.label === 'REAL';
                                return (
                                    <div
                                        key={r.model}
                                        className={[
                                            'flex-1 min-w-[140px] rounded-lg border px-4 py-3',
                                            isReal
                                                ? 'border-green-300 bg-green-50'
                                                : 'border-red-300 bg-red-50',
                                        ].join(' ')}
                                    >
                                        <div className="text-xs font-semibold text-gray-500 uppercase tracking-wide mb-1">
                                            {r.model}
                                        </div>
                                        <div
                                            className={`text-base font-bold ${
                                                isReal
                                                    ? 'text-green-700'
                                                    : 'text-red-700'
                                            }`}
                                        >
                                            {isReal ? 'THẬT' : 'GIẢ'}
                                        </div>
                                        <div className="text-xs text-gray-500 mt-0.5">
                                            {Math.round(r.confidence * 100)}% tự
                                            tin
                                        </div>
                                    </div>
                                );
                            })}
                        </div>
                    </div>
                )}

                {/* Debate transcript */}
                {(allTurns.length > 0 || currentTurnAgent) && (
                    <div className="mt-6">
                        <DebateTranscript
                            turns={allTurns}
                            currentTurnAgent={currentTurnAgent}
                            currentTurnText={currentTurnText}
                            weightBreakdown={weightBreakdown}
                            showBadges={showBadges}
                            debateConverged={debateConverged}
                            debateAgreedVerdict={debateAgreedVerdict}
                        />
                    </div>
                )}

                {/* Verdict card */}
                {verdict && requestId && (
                    <div className="mt-6">
                        <VerdictCard
                            verdict={verdict}
                            weightBreakdown={weightBreakdown!}
                            requestId={requestId}
                        />
                    </div>
                )}

                {/* Evidence panel — revealed with verdict (D-05) */}
                {showEvidence && (
                    <div className="mt-6">
                        <EvidencePanel
                            evidenceReal={evidenceReal}
                            evidenceFake={evidenceFake}
                        />
                    </div>
                )}
            </div>
        </div>
    );
}
