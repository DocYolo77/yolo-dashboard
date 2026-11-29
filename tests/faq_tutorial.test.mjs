import {test} from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import {sections,normalize,matches,renderSections} from '../assets/faq-tutorial.mjs';

test('FAQ covers every dashboard module with distinct parameter explanations',()=>{
  assert.equal(sections.length,8);
  assert.equal(new Set(sections.map(s=>s.id)).size,sections.length);
  assert.ok(sections.reduce((n,s)=>n+s.items.length,0)>=50);
  for(const section of sections){
    assert.ok(section.intro.length>30);
    for(const item of section.items){assert.equal(item.length,3);assert.ok(item[0].length>3);assert.ok(item.slice(1).every(value=>typeof value==='string'&&value.length>30));}
  }
  const text=renderSections();
  for(const label of ['40 / 30 / 30','EMA10','EMA20','ADR20','ADTV20','ATR ext.','PP','5T','20T','VIX','RSP','SMA200','Put/Call','1R'])assert.ok(text.includes(label),label);
  assert.doesNotMatch(text,/Momentum-Umfeld|Fortsetzung nach|Market Regime|QQQ Health|Vergleichsstand|Betriebsabnahme/);
});
test('FAQ search handles accents, keeps matched details and returns an empty result honestly',()=>{
  assert.equal(normalize('Relative Stärke Weiß'),'relative starke weiss');
  assert.ok(matches(['Stärke','Erklärung','Beispiel'],'starke',{title:'Test'}));
  assert.ok(matches(['ATR14','Test','Beispiel'],'ATR',{title:'Test'}));
  assert.equal(matches(['Zustandsmatrix','Test','Beispiel'],'ATR',{title:'Test'}),false);
  const adr=renderSections('ADR20');
  assert.ok(adr.includes('ADR20'));assert.match(adr,/<details[^>]+open/);assert.doesNotMatch(adr,/id="calculator"/);
  assert.equal(renderSections('nonexistent-unicorn-82637'),'');
  assert.ok(renderSections('Momentum Regime').includes('id="regime"'));
});
test('FAQ is reachable from every main page, with a usable search and unique active navigation',()=>{
  for(const file of ['market-overview.html','dashboard-details.html','marktbreite.html','stock-screener.html','faq-tutorial.html']){
    const html=fs.readFileSync(new URL('../'+file,import.meta.url),'utf8');
    assert.match(html,/href="faq-tutorial.html"/);
    if(file==='faq-tutorial.html'){
      assert.equal((html.match(/aria-current="page"/g)||[]).length,1);
      for(const id of ['faqSearch','faqContent','faqToc','faqLive','faqExpand','faqCollapse','faqEmpty'])assert.ok(html.includes(`id="${id}"`));
      assert.ok(html.includes('aria-live="polite"'));
    }
  }
});
