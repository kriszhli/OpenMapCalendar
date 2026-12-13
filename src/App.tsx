import { useEffect, useState } from 'react';
import Journal from './journal/Journal';
import { localDateString } from './types';

const entry = new URLSearchParams(window.location.search);

export default function App() {
  const [today, setToday] = useState(() => localDateString(new Date()));
  useEffect(() => {
    let timer: number;
    const update = () => {
      const now = new Date();
      setToday(localDateString(now));
      const midnight = new Date(now);
      midnight.setHours(24, 0, 0, 0);
      window.clearTimeout(timer);
      timer = window.setTimeout(update, midnight.getTime() - now.getTime());
    };
    update();
    window.addEventListener('focus', update);
    return () => {
      window.clearTimeout(timer);
      window.removeEventListener('focus', update);
    };
  }, []);
  return <Journal entry={entry} today={today} />;
}
