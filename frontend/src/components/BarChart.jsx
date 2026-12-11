// Single-series bar chart: thin rounded bars, light gridlines, hover tooltip.
// The selected bar is blue; the others are muted so the eye goes to it.
import { Bar, BarChart as RBarChart, CartesianGrid, Cell, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";

function Tip({ active, payload, label, xLabel, format }) {
  if (!active || !payload?.length) return null;
  return <div className="chart-tip"><span>{xLabel} {label}</span><b>{format(payload[0].value)}</b></div>;
}

export default function BarChart({ data, x, y, highlight, xLabel = "", format = (v) => v.toLocaleString() }) {
  return (
    <div className="chart">
      <ResponsiveContainer width="100%" height="100%">
        <RBarChart data={data} margin={{ top: 8, right: 4, left: 0, bottom: 0 }}>
          <CartesianGrid vertical={false} stroke="#eef1f6" />
          <XAxis dataKey={x} tickLine={false} axisLine={{ stroke: "#d9dfea" }} />
          <YAxis tickLine={false} axisLine={false} width={64} tickFormatter={format} tickCount={4} />
          <Tooltip cursor={{ fill: "rgba(49,87,213,0.06)" }} content={<Tip xLabel={xLabel} format={format} />} />
          <Bar dataKey={y} radius={[4, 4, 0, 0]} maxBarSize={22}>
            {data.map((d) => <Cell key={d[x]} fill={highlight === undefined || d[x] === highlight ? "#3157d5" : "#c7d1e6"} />)}
          </Bar>
        </RBarChart>
      </ResponsiveContainer>
    </div>
  );
}
