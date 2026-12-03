function editTimestamp(value) {
  const date=new Date(value);
  if(!Number.isFinite(date.getTime()))return {date:"",time:""};
  return {date:date.toLocaleDateString("en-GB"),time:date.toLocaleTimeString("en-GB",{hour12:false})};
}
export default function ReportEditHistory({history=[]}) {
  return <section className="report-edit-history" aria-label="Edit history">
    <h3>Edit history</h3>
    {!history.length?<p>No edits recorded.</p>:<div className="sheet-table-scroll">
      <table><thead><tr><th>User</th><th>Date</th><th>Time (local)</th><th>Edit remarks</th></tr></thead>
        <tbody>{[...history].reverse().map((entry,index)=>{
          const stamp=editTimestamp(entry.editedAt);
          return <tr key={entry.editedAt+":"+index}>
            <td>{entry.userName?entry.userName+" ("+entry.userCode+")":entry.userCode}</td>
            <td>{stamp.date}</td><td>{stamp.time}</td><td className="history-remarks">{entry.remarks}</td>
          </tr>;
        })}</tbody>
      </table>
    </div>}
  </section>;
}
