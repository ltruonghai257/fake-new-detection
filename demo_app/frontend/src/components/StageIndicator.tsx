import { STAGE_LABELS, StageName } from '../types';

interface Props {
    stages: readonly StageName[];
    currentStage: StageName | null;
    completedStages: StageName[];
}

export default function StageIndicator({
    stages,
    currentStage,
    completedStages,
}: Props) {
    return (
        <ol
            aria-label="Tiến trình phân tích"
            className="grid gap-2 sm:grid-cols-5 sm:gap-1"
        >
            {stages.map((stage, idx) => {
                const isActive = currentStage === stage;
                const isDone = completedStages.includes(stage) && !isActive;
                return (
                    <li
                        key={stage}
                        className="flex items-center gap-2 sm:flex-col sm:items-stretch sm:text-center"
                    >
                        <span
                            aria-current={isActive ? 'step' : undefined}
                            className={[
                                'flex min-h-9 flex-1 items-center justify-center rounded-lg px-2 py-2 text-xs font-semibold transition-colors sm:text-[13px]',
                                isActive
                                    ? 'bg-blue-700 text-white ring-2 ring-blue-200 ring-offset-1'
                                    : isDone
                                      ? 'bg-emerald-100 text-emerald-800'
                                      : 'bg-slate-100 text-slate-600',
                            ].join(' ')}
                        >
                            {isDone && (
                                <span aria-hidden="true" className="mr-1">
                                    ✓
                                </span>
                            )}
                            {STAGE_LABELS[stage]}
                        </span>
                        {idx < stages.length - 1 && (
                            <span
                                aria-hidden="true"
                                className="text-slate-400 sm:hidden"
                            >
                                ↓
                            </span>
                        )}
                    </li>
                );
            })}
        </ol>
    );
}
