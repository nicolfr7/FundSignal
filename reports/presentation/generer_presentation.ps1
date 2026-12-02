param([string]$Destination = $PSScriptRoot)
$ErrorActionPreference = 'Stop'
$Root = (Resolve-Path "$PSScriptRoot/../..").Path
$Build = "$Root/artifacts/presentation_build"
$Data = Get-Content -Raw -Encoding utf8 "$PSScriptRoot/contenu_slides.json" | ConvertFrom-Json
$Destination = (New-Item -ItemType Directory -Force $Destination).FullName
function Couleur([string]$Hex) {
    $r=[Convert]::ToInt32($Hex.Substring(0,2),16)
    $g=[Convert]::ToInt32($Hex.Substring(2,2),16)
    $b=[Convert]::ToInt32($Hex.Substring(4,2),16)
    return ($r + 256*$g + 65536*$b)
}
$Navy=Couleur '132F45'; $Ink=Couleur '25445A'; $Blue=Couleur '116489'
$Muted=Couleur '526879'; $Pale=Couleur 'E5F0F6'; $Grey=Couleur 'F0F3F5'
$White=Couleur 'FFFFFF'; $Line=Couleur 'CADCE6'; $Sky=Couleur 'A8DCF4'
function Zone($s,$x,$y,$w,$h,$color) {
    $o=$s.Shapes.AddShape(1,$x,$y,$w,$h)
    $o.Fill.ForeColor.RGB=$color
    $o.Line.Visible=0
}
function Txt($s,$t,$x,$y,$w,$h,$size,$color=$Ink,$bold=$false,$align=1) {
    $o=$s.Shapes.AddTextbox(1,$x,$y,$w,$h)
    $f=$o.TextFrame
    $f.MarginLeft=0; $f.MarginRight=0; $f.MarginTop=0; $f.MarginBottom=0
    $f.WordWrap=-1; $f.AutoSize=0
    $r=$f.TextRange; $r.Text=[string]$t
    $r.Font.Name='Aptos'; $r.Font.Size=$size; $r.Font.Color.RGB=$color
    if($bold){$r.Font.Bold=-1}
    $r.ParagraphFormat.Alignment=$align
}
function Note($s,$text) {
    foreach($shape in $s.NotesPage.Shapes){
        if($shape.Type -eq 14 -and $shape.PlaceholderFormat.Type -eq 2){
            $shape.TextFrame.TextRange.Text=$text
            break
        }
    }
}
function Ligne($s,$color=$Line,$y=490) { Zone $s 48 $y 864 1 $color }
function Pied($s,$number,$dark=$false) {
    $co=$Muted; if($dark){$co=$Sky}
    Ligne $s $co
    Txt $s 'ESILV  /  INFORMATIQUE ET FINANCE' 48 501 400 15 10 $co
    Txt $s $number 821 501 91 15 10 $co $true 3
}
function Cadre($s,$tag,$title,$number) {
    $s.FollowMasterBackground=0
    $s.Background.Fill.ForeColor.RGB=$White
    Txt $s $tag.ToUpperInvariant() 48 30 845 20 12 $Blue $true
    Txt $s $title 48 54 865 58 34 $Navy $true
    Pied $s $number
}
function Appel($s,$t,$y=439) {
    Zone $s 48 $y 864 39 $Pale
    Txt $s $t 63 ($y+8) 837 32 14 $Navy $true
}
function Lignes($s,$rows,$y=132,$intervalle=77) {
    foreach($row in $rows){
        $parts=$row.Split('|',2)
        Txt $s $parts[0] 48 $y 242 53 20 $Blue $true
        Txt $s $parts[1] 302 $y 594 65 19 $Ink
        $y+=$intervalle
    }
}
function Tableau($s,$rows,$x,$y,$width,$height,$weights) {
    $parts=($rows[0]).Split('|'); $cols=$parts.Count
    $o=$s.Shapes.AddTable($rows.Count,$cols,$x,$y,$width,$height)
    $tab=$o.Table
    for($i=1;$i -le $cols;$i++){ $tab.Columns.Item($i).Width=[single]($width*$weights[$i-1]) }
    for($r=1;$r -le $rows.Count;$r++){
        $tab.Rows.Item($r).Height=[single]($height/$rows.Count)
        $values=$rows[$r-1].Split('|')
        for($c=1;$c -le $cols;$c++){
            $cell=$tab.Cell($r,$c).Shape
            $cell.Fill.Solid()
            $cell.Fill.ForeColor.RGB= if($r -eq 1){$Navy}elseif($values[0] -eq 'XGBoost L1' -or $values[0] -eq 'Top 10 %'){$Pale}elseif($r%2 -eq 0){$Grey}else{$White}
            $tf=$cell.TextFrame
            $tf.MarginLeft=10; $tf.MarginRight=8; $tf.MarginTop=1; $tf.MarginBottom=1
            $tf.VerticalAnchor=3
            $tr=$tf.TextRange; $tr.Text=$values[$c-1]; $tr.Font.Name='Aptos'
            $tr.Font.Size=if($rows.Count -gt 8){15}else{18}
            $tr.Font.Color.RGB=if($r -eq 1){$White}else{$Navy}
            if($r -eq 1 -or $values[0] -eq 'XGBoost L1' -or $values[0] -eq 'Top 10 %'){$tr.Font.Bold=-1}
            if($c -gt 1){$tr.ParagraphFormat.Alignment=2}
        }
    }
}
function Frise($s,$rows,$y=150,$height=104) {
    $w=864/$rows.Count
    for($i=0;$i -lt $rows.Count;$i++){
        $p=$rows[$i].Split('|')
        $x=48+$w*$i
        $col=if($p[0] -eq 'Purge'){$Grey}else{$Pale}
        Zone $s $x $y ($w-8) $height $col
        Txt $s $p[0] ($x+7) ($y+12) ($w-22) 29 16 $Blue $true 2
        Txt $s $p[1] ($x+7) ($y+42) ($w-22) 30 15 $Navy $false 2
        if($p.Count -gt 2){Txt $s $p[2] ($x+7) ($y+69) ($w-22) 28 20 $Navy $true 2}
    }
}
function Chiffres($s,$rows,$x,$y,$w) {
    $pas=$w/$rows.Count
    for($i=0;$i -lt $rows.Count;$i++){
        $p=$rows[$i].Split('|',2)
        Txt $s $p[0] ($x+$i*$pas) $y ($pas-8) 57 37 $Blue $true
        Txt $s $p[1] ($x+$i*$pas) ($y+54) ($pas-8) 52 16 $Muted
    }
}
function Image($s,$name,$x,$y,$w,$h) {
    $o=$s.Shapes.AddPicture("$Build/$name.png",0,-1,$x,$y,-1,-1)
    $o.LockAspectRatio=-1
    $fact=[Math]::Min($w/$o.Width,$h/$o.Height)
    $o.Width=[single]($o.Width*$fact)
    $o.Left=[single]($x+($w-$o.Width)/2)
    $o.Top=[single]($y+($h-$o.Height)/2)
}
$App=New-Object -ComObject PowerPoint.Application
$Deck=$App.Presentations.Add(0)
try {
    $Deck.PageSetup.SlideWidth=960; $Deck.PageSetup.SlideHeight=540
    $s=$Deck.Slides.Add(1,12)
    $s.FollowMasterBackground=0; $s.Background.Fill.ForeColor.RGB=$Navy
    Zone $s 48 72 66 3 $Sky
    Txt $s 'ESILV  /  4e ANNÉE  /  INFORMATIQUE ET FINANCE' 48 43 866 24 13 $Sky $true
    Txt $s "Prédiction des financements en fonds propres ultérieurs par Machine Learning à partir des données SEC Form D" 48 116 846 170 43 $White $true
    Txt $s 'Predicting Subsequent Equity Funding Using Machine Learning and SEC Form D Data' 48 312 827 55 18 $Sky
    Txt $s "Année universitaire 2026–2027  •  Enseignante : Nédra Mellouli" 48 410 856 24 15 $White
    Txt $s 'Équipe : [noms à confirmer]' 48 442 856 26 15 $White
    Pied $s '01 / 15' $true
    for($i=0;$i -lt $Data.Count;$i++){
        $n=$i+2; $row=$Data[$i]; $tag=$row[0]; $title=$row[1]; $d=@($row | Select-Object -Skip 2)
        $s=$Deck.Slides.Add($n,12)
        $page=if($n -le 15){'{0:00} / 15' -f $n}else{'A{0:00} / 13' -f ($n-15)}
        Cadre $s $tag $title $page
        switch ($n) {
            2 { Lignes $s $d 145 99 }
            3 {
                Txt $s ($d[0].Split('|',2)[1]) 48 126 864 125 30 $Navy $true
                Ligne $s $Line 274
                Lignes $s $d[1..2] 300 77
            }
            4 {
                Frise $s $d[0..3] 159 99
                Chiffres $s $d[4..7] 49 318 865
            }
            5 {
                Frise $s $d[0..2] 150 102
                Txt $s $d[3] 48 279 859 54 21 $Blue $true
                Txt $s $d[4] 48 346 849 87 20 $Ink
            }
            6 {
                Chiffres $s $d[0..1] 48 119 423
                Image $s 'eda' 443 109 469 322
                $yy=221
                foreach($r in $d[2..4]){
                    $p=$r.Split('|',2); Txt $s $p[0] 48 $yy 372 25 16 $Blue $true
                    Txt $s $p[1] 48 ($yy+24) 381 46 14 $Ink
                    $yy+=70
                }
                Txt $s 'Taux par groupe sur les données de développement' 465 437 430 25 13 $Muted $false 2
            }
            7 {
                Frise $s $d[0..4] 144 106
                Txt $s $d[5] 48 288 864 30 19 $Navy $true
                Txt $s $d[6] 48 330 864 30 19 $Navy $true
                Txt $s 'Un découpage aléatoire peut mélanger les dates et les horizons des labels.' 48 370 864 28 17 $Muted
                Appel $s $d[7] 424
            }
            8 { Lignes $s $d 135 77 }
            9 { Tableau $s $d[0..6] 48 127 864 305 @(0.78,0.22); Appel $s $d[7] }
            10 {
                Frise $s $d[0..2] 136 101
                Txt $s $d[3] 48 268 854 74 22 $Ink
                Appel $s $d[4] 411
            }
            11 { Lignes $s $d 134 78 }
            12 {
                Tableau $s $d[0..5] 48 126 555 252 @(0.56,0.21,0.23)
                Chiffres $s @($d[6]) 643 126 260
                Txt $s $d[7] 643 216 268 52 16 $Navy $true
                Txt $s $d[8] 643 277 268 62 18 $Blue $true
                Txt $s $d[10] 643 343 268 76 16 $Muted
                Appel $s $d[9] 432
            }
            13 {
                Image $s 'shap_blocs' 46 110 537 278
                Txt $s $d[3] 605 139 300 128 22 $Navy $true
                Txt $s $d[4] 605 278 300 69 18 $Blue
                Appel $s $d[5]
            }
            14 {
                Tableau $s $d[0..3] 48 132 864 166 @(0.42,0.34,0.24)
                Chiffres $s $d[4..6] 48 324 864
                Appel $s $d[7] 436
            }
            15 { Lignes $s $d 141 104 }
            16 { Lignes $s $d[0..3] 126 72; Appel $s $d[4] }
            17 { Lignes $s $d 126 82 }
            18 { Tableau $s $d[0..2] 48 145 864 175 @(0.13,0.29,0.31,0.27); Appel $s $d[3] }
            19 { Lignes $s $d 127 81 }
            20 { Lignes $s $d 127 80 }
            21 { Tableau $s $d[0..7] 48 130 864 284 @(0.52,0.24,0.24); Appel $s $d[8] }
            22 { Tableau $s $d[0..9] 48 118 864 306 @(0.40,0.15,0.15,0.15,0.15); Appel $s $d[10] }
            23 { Image $s 'roc_pr' 48 105 864 312; Appel $s $d[0] }
            24 { Tableau $s $d[0..5] 48 135 864 262 @(0.39,0.18,0.43); Appel $s $d[6] }
            25 { Image $s 'calibration' 48 106 864 317; Appel $s $d[0] }
            26 { Tableau $s $d[0..4] 48 133 864 226 @(0.44,0.16,0.19,0.21); Appel $s $d[5] }
            27 { Image $s 'shap_dependance' 48 103 864 311; Appel $s $d[0] }
            28 { Lignes $s $d[0..3] 126 73; Appel $s $d[4] }
        }
        Note $s ($title + [Environment]::NewLine + ($d -join [Environment]::NewLine))
    }
    $oral="$PSScriptRoot/texte_oral.md"
    if(Test-Path $oral){
        $oralText=Get-Content $oral -Raw -Encoding utf8
        foreach($m in [regex]::Matches($oralText,'(?ms)^### Diapositive (\d{2})[^\r\n]*\r?\n\s*\*\*À prononcer\.\*\*\s+(.+?)\r?\n\r?\n')){
            Note ($Deck.Slides.Item([int]$m.Groups[1].Value)) $m.Groups[2].Value
        }
    }
    $Deck.SaveAs("$Destination/Presentation_Finale.pptx",24)
    $Deck.SaveCopyAs("$Destination/Presentation_Finale.pdf",32)
} finally {
    $Deck.Close()
    [void][Runtime.InteropServices.Marshal]::ReleaseComObject($App)
}

