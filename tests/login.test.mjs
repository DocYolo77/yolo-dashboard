import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync, readdirSync} from 'node:fs';

const source = readFileSync('assets/login.js', 'utf8');

test('every dashboard page loads the password page in its head', () => {
  for (const name of readdirSync('.').filter(file => file.endsWith('.html') && file !== 'index.html'))
    assert.match(readFileSync(name, 'utf8').split('</head>')[0], /<script src="assets\/login\.js/, name);
});

test('passwords are stored as one SHA-256 hash per month', () => {
  const entries = [...source.matchAll(/'(\d{4}-\d{2})': '([^']*)'/g)];
  assert.ok(entries.length);
  for (const [, , hash] of entries) assert.match(hash, /^[a-f0-9]{64}$/);
});
