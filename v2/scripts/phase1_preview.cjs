const sharp = require(process.argv[2]);
const fs = require('fs');
const path = require('path');
async function main() {
  if (!fs.statSync(process.argv[3]).isDirectory()) {
    await sharp(process.argv[3]).png().toFile(process.argv[4]);
    return;
  }
  const folder = process.argv[3];
  const inputs = [];
  for (let i = 1; i <= 12; i++) {
    const png = await sharp(path.join(folder, `X${i}.svg`)).resize(460,280).png().toBuffer();
    inputs.push({input:png,left:((i-1)%3)*460,top:Math.floor((i-1)/3)*280});
  }
  await sharp({create:{width:1380,height:1120,channels:3,background:'white'}}).composite(inputs).png().toFile(process.argv[4]);
}
main().then(()=>console.log('Figure preview rendered.')).catch(e=>{console.error(e.message);process.exit(1)});
