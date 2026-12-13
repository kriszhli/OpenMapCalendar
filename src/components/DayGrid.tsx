import React from 'react';
import { LayoutGroup } from 'framer-motion';
import type { ViewMode, TimeBlock } from '../types';
import DayCard from './DayCard';
import './DayGrid.css';

interface DayGridProps {
    numDays: number;
    startDate: Date;
    startHour: number;
    endHour: number;
    viewMode: ViewMode;
    events: Record<number, TimeBlock[]>;
    hoveredEventId: string | null;
    onPreview?: (block: TimeBlock) => void;
    onBlockCreated: (block: TimeBlock) => void;
    onBlockUpdated: (block: TimeBlock) => void;
    onBlockDeleted: (block: TimeBlock) => void;
    onHoverEvent: (id: string | null) => void;
    dayViewIndex: number;
    focusEventId?: string;
}

const DayGrid: React.FC<DayGridProps> = ({ numDays, viewMode, events, dayViewIndex, ...cardProps }) => {
    const days = viewMode === 'day' ? [dayViewIndex] : Array.from({ length: numDays }, (_, i) => i);
    return (
        <LayoutGroup>
            <div className={`day-grid ${viewMode}-view`}>
                {days.map((day) => (
                    <DayCard
                        key={day}
                        {...cardProps}
                        dayIndex={day}
                        events={events[day] ?? []}
                        showDate={viewMode !== 'day'}
                    />
                ))}
            </div>
        </LayoutGroup>
    );
};

export default DayGrid;
