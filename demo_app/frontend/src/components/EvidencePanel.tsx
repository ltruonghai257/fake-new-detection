import { useState } from 'react';
import { Evidence } from '../types';

interface Props {
    evidenceReal: Evidence[];
    evidenceFake: Evidence[];
}

const TIER_CLASSES: Record<Evidence['source_tier'], string> = {
    trusted: 'bg-green-100 text-green-700',
    flagged: 'bg-orange-100 text-orange-700',
    social: 'bg-blue-100 text-blue-700',
    unknown: 'bg-gray-100 text-gray-600',
};

const TIER_LABELS: Record<Evidence['source_tier'], string> = {
    trusted: 'Đáng tin',
    flagged: 'Nghi vấn',
    social: 'Mạng xã hội',
    unknown: 'Không rõ',
};

function EvidenceItem({ item }: { item: Evidence }) {
    return (
        <div className="border border-gray-200 rounded-lg p-3">
            <div className="flex items-start justify-between gap-2 mb-1">
                <a
                    href={item.url}
                    target="_blank"
                    rel="noreferrer"
                    className="text-sm font-medium leading-6 text-blue-700 underline decoration-blue-200 underline-offset-2 hover:text-blue-900 line-clamp-2"
                >
                    {item.title || item.url}
                </a>
                <span
                    className={`text-xs px-2 py-0.5 rounded-full whitespace-nowrap ${
                        TIER_CLASSES[item.source_tier]
                    }`}
                >
                    {TIER_LABELS[item.source_tier]}
                </span>
            </div>
            {item.snippet && (
                <p className="text-gray-600 text-xs line-clamp-3">
                    {item.snippet}
                </p>
            )}
        </div>
    );
}

export default function EvidencePanel({ evidenceReal, evidenceFake }: Props) {
    const [activeTab, setActiveTab] = useState<'real' | 'fake'>('real');
    const items = activeTab === 'real' ? evidenceReal : evidenceFake;

    return (
        <section
            aria-labelledby="evidence-heading"
            className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm sm:p-6"
        >
            <h2
                id="evidence-heading"
                className="text-lg font-semibold text-slate-900"
            >
                Bằng chứng đối chiếu
            </h2>
            {/* Tabs (D-06) */}
            <div
                role="tablist"
                aria-label="Nhóm bằng chứng"
                className="mt-4 flex gap-1 rounded-lg bg-slate-100 p-1"
            >
                <button
                    role="tab"
                    aria-selected={activeTab === 'real'}
                    aria-controls="evidence-list"
                    className={`min-h-10 flex-1 rounded-md px-3 py-2 text-sm font-medium transition-colors focus:outline-none focus:ring-2 focus:ring-blue-500 ${
                        activeTab === 'real'
                            ? 'bg-white text-blue-800 shadow-sm'
                            : 'text-slate-600 hover:text-slate-900'
                    }`}
                    onClick={() => setActiveTab('real')}
                >
                    Nguồn ủng hộ ({evidenceReal.length})
                </button>
                <button
                    role="tab"
                    aria-selected={activeTab === 'fake'}
                    aria-controls="evidence-list"
                    className={`min-h-10 flex-1 rounded-md px-3 py-2 text-sm font-medium transition-colors focus:outline-none focus:ring-2 focus:ring-blue-500 ${
                        activeTab === 'fake'
                            ? 'bg-white text-blue-800 shadow-sm'
                            : 'text-slate-600 hover:text-slate-900'
                    }`}
                    onClick={() => setActiveTab('fake')}
                >
                    Nguồn phản bác ({evidenceFake.length})
                </button>
            </div>
            {items.length === 0 ? (
                <p className="text-gray-400 text-sm text-center py-4">
                    Không có bằng chứng
                </p>
            ) : (
                <div
                    id="evidence-list"
                    role="tabpanel"
                    className="mt-4 space-y-3"
                >
                    {items.map((item, idx) => (
                        <EvidenceItem key={item.url || idx} item={item} />
                    ))}
                </div>
            )}
        </section>
    );
}
