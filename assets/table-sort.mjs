export function sortRows(rows,column,descending){
  if(!column)return rows;
  const {value,text}=column,direction=descending?-1:1;
  const present=v=>text?typeof v==='string'&&v.trim().length>0:Number.isFinite(v);
  return [...rows].sort((a,b)=>{
    const av=value(a),bv=value(b);
    if(!present(av))return present(bv)?1:0;
    if(!present(bv))return -1;
    return direction*(text?av.localeCompare(bv,'de',{numeric:true}):av-bv);
  });
}
