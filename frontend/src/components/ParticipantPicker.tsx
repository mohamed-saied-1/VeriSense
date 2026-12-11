import { Link } from "react-router-dom";
import { useApp } from "../state";
import { Field, inputCls } from "./ui";

export function ParticipantPicker({ label = "Claimed identity" }: { label?: string }) {
  const { participants, selectedId, setSelectedId, loading } = useApp();
  if (!loading && participants.length === 0)
    return <p className="rounded-lg border border-dashed border-line p-3 text-sm text-mute">No one is enrolled yet. <Link to="/enroll" className="text-cyan underline">Enrol a participant</Link> first.</p>;
  return (
    <Field label={label}>
      <select className={inputCls} value={selectedId} onChange={(e) => setSelectedId(e.target.value)}>
        <option value="">Choose a participant</option>
        {participants.map((p) => <option key={p.id} value={p.id}>{p.display_name} ({p.id.slice(0, 6)})</option>)}
      </select>
    </Field>
  );
}
