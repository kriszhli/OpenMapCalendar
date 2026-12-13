import React, { useRef, useState, useEffect } from 'react';
import { motion } from 'framer-motion';
import type { TimeBlock } from '../types';
import { minutesToPx, minutesToTime } from '../types';
import TimeRuler from './TimeRuler';
import DragSelectionLayer from './DragSelectionLayer';
import EventBlock from './EventBlock';
import './DayCard.css';

interface DayCardProps {
    dayIndex: number;
    startDate: Date;
    startHour: number;
    endHour: number;
    events: TimeBlock[];
    hoveredEventId: string | null;
    onPreview?: (block: TimeBlock) => void;
    onBlockCreated: (block: TimeBlock) => void;
    onBlockUpdated: (block: TimeBlock) => void;
    onBlockDeleted: (block: TimeBlock) => void;
    onHoverEvent: (id: string | null) => void;
    showDate: boolean;
    focusEventId?: string;
}

const DAY_NAMES = ['Sun', 'Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat'];

const DayCard: React.FC<DayCardProps> = ({
    dayIndex,
    startDate,
    startHour,
    endHour,
    events,
    hoveredEventId,
    onPreview,
    onBlockCreated,
    onBlockUpdated,
    onBlockDeleted,
    onHoverEvent,
    showDate,
    focusEventId,
}) => {
    const bodyRef = useRef<HTMLDivElement>(null);
    const [bodyHeight, setBodyHeight] = useState(0);
    const [hoveredMinute, setHoveredMinute] = useState<number | null>(null);
    const [dragMinutes, setDragMinutes] = useState<{ start: number; end: number } | null>(null);

    useEffect(() => {
        const el = bodyRef.current;
        if (!el) return;

        const observer = new ResizeObserver(([entry]) => {
            setBodyHeight(entry.contentRect.height);
        });
        observer.observe(el);
        return () => observer.disconnect();
    }, []);

    useEffect(() => {
        if (!focusEventId || !bodyHeight) return;
        bodyRef.current
            ?.querySelector(`[data-event-id="${CSS.escape(focusEventId)}"]`)
            ?.scrollIntoView({ block: 'nearest', inline: 'nearest' });
    }, [bodyHeight, focusEventId]);

    // Calculate display date
    const displayDate = new Date(startDate);
    displayDate.setDate(displayDate.getDate() + dayIndex);
    const dayName = DAY_NAMES[displayDate.getDay()];
    const dateNum = displayDate.getDate().toString().padStart(2, '0');

    const hoverLineY = hoveredMinute !== null ? minutesToPx(hoveredMinute, startHour, endHour, bodyHeight) : 0;

    return (
        <motion.div
            className="day-card"
            layout
            layoutId={`day-card-${dayIndex}`}
            transition={{
                layout: { type: 'spring', stiffness: 300, damping: 30 },
            }}
        >
            {showDate && (
                <div className="day-card-header">
                    <span className="day-card-number">{dateNum}</span>
                    <span className="day-card-label">{dayName}</span>
                </div>
            )}

            <div className="day-card-body" ref={bodyRef}>
                {bodyHeight > 0 && (
                    <>
                        {/* Full-width hover line */}
                        {hoveredMinute !== null && (
                            <div className="day-card-hover-line" style={{ top: hoverLineY }} />
                        )}

                        <TimeRuler
                            startHour={startHour}
                            endHour={endHour}
                            height={bodyHeight}
                            hoveredMinute={hoveredMinute}
                            events={events}
                            dragMinutes={dragMinutes}
                        />

                        {!onPreview && (
                            <DragSelectionLayer
                                dayIndex={dayIndex}
                                startHour={startHour}
                                endHour={endHour}
                                containerHeight={bodyHeight}
                                onBlockCreated={onBlockCreated}
                                onHoverMinuteChange={setHoveredMinute}
                                onDragMinutesChange={setDragMinutes}
                            />
                        )}

                        {events.map((block) =>
                            onPreview ? (
                                <button
                                    key={block.id}
                                    data-event-id={block.id}
                                    className="event-block sample-event"
                                    style={{
                                        top: minutesToPx(block.startMinutes, startHour, endHour, bodyHeight),
                                        height:
                                            minutesToPx(block.endMinutes, startHour, endHour, bodyHeight) -
                                            minutesToPx(block.startMinutes, startHour, endHour, bodyHeight),
                                    }}
                                    title={block.description}
                                    onFocus={() => onHoverEvent(block.id)}
                                    onBlur={() => onHoverEvent(null)}
                                    onMouseEnter={() => onHoverEvent(block.id)}
                                    onMouseLeave={() => onHoverEvent(null)}
                                    onClick={() => onPreview(block)}
                                >
                                    <strong>{block.title}</strong>
                                    <span>
                                        {minutesToTime(block.startMinutes)}–{minutesToTime(block.endMinutes)} ·{' '}
                                        {block.location?.name}
                                    </span>
                                </button>
                            ) : (
                                <EventBlock
                                    key={block.id}
                                    block={block}
                                    startHour={startHour}
                                    endHour={endHour}
                                    containerHeight={bodyHeight}
                                    isHighlighted={hoveredEventId === block.id}
                                    onUpdate={onBlockUpdated}
                                    onDelete={onBlockDeleted}
                                    onHoverEvent={onHoverEvent}
                                />
                            ),
                        )}
                    </>
                )}
            </div>
        </motion.div>
    );
};

export default React.memo(DayCard);
