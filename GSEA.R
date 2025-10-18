library(readxl)
library(ggplot2)

# Read expression data
exp = read.table("./R01/GSEA/RNA-seq(counts)63.tsv",
                 check.names = F, # Don't check column names to avoid modifications
                 #sep = ",", dec = ".", 
                 row.names = 1, # Use first column as row names
                 header = T # Use first row as headers
                 )


# Read clinical data
ith <- read_excel("./R01/GSEA/ITH_Index.xlsx", col_names = TRUE)
Group <- ith[, c("ITH_index")]

# Filter genes: keep genes expressed in more than half of the samples
exp = exp[apply(exp, 1, function(x) sum(x > 0) > 0.5*ncol(exp)), ]
# Apply function to each row of exp: count samples with expression > 0 and check if greater than half the samples
# Increase 0.5 for stricter filtering if needed
#nrow(exp)

# Sample clustering (commented out)
#library(pheatmap)
## argument use="c" stops an error if there are any missing data points
#corMatrix <- cor(exp,use="c")
#pheatmap(corMatrix)


# DESeq2 differential expression analysis----------------

library(DESeq2)
colData <- data.frame(row.names = colnames(exp), 
                      condition = Group)
colData$ITH_index <- factor(colData$ITH_index)

# Project directory
proj <- "D:/superdeep/R01/GSEA/"

# Create DESeqDataSet object
if(!file.exists(paste0(proj, "_ITH.Rdata"))){
  dds <- DESeqDataSetFromMatrix(
    countData = exp,
    colData = colData,
    design = ~ ITH_index
  )
  dds <- DESeq(dds)
  save(dds, file = paste0(proj, "_ITH.Rdata"))
} # Use DESeqDataSetFromMatrix() to organize data and perform differential analysis

load(file = paste0(proj, "_ITH.Rdata"))
class(dds)
res <- results(dds, contrast = c("ITH_index", "1", "0"))

# Check contrast
c("ITH_index", rev(levels(Group)))
class(res)

# Process results
DEG1 <- as.data.frame(res)
library(dplyr)
DEG1 <- arrange(DEG1, pvalue)
DEG1 <- na.omit(DEG1)
head(DEG1)

# DEG1 is a data frame of differentially expressed genes with gene symbols as row names, containing log2FoldChange and p-value
gene_df <- as.data.frame(DEG1)
gene_df$SYMBOL <- rownames(DEG1) # Add row names as a new column

## Create gene list for GSEA
## 1. Extract log2FC values
geneList <- gene_df$log2FoldChange
## 2. Assign gene symbols as names
names(geneList) <- gene_df$SYMBOL
## 3. Sort by log2FC (descending order)
geneList <- sort(geneList, decreasing = TRUE)

## Read hallmark gene sets
library(clusterProfiler)
hallmarks <- read.gmt(paste0(proj, "h.all.v2024.1.Hs.symbols.gmt"))

## GSEA analysis-------------------------------
#library(stats)
# Run GSEA analysis
if(!file.exists(paste0(proj, "_GSEA.Rdata"))){
  gsea_res <- GSEA(geneList, # Use log2FoldChange as gene list
                 TERM2GENE = hallmarks,
                 minGSSize = 15,
                 maxGSSize = 200,
                 pAdjustMethod = "BH",
                 eps = 0,
                 verbose = FALSE)
  gsea_res@result$Description <- gsub("_", " ", gsea_res@result$Description)
  # Save results
  save(gsea_res, file = paste0(proj, "_GSEA.Rdata"))
}

load(file = paste0(proj, "_GSEA.Rdata"))
yd <- data.frame(gsea_res)
#write.csv(yd, file = (paste0(proj, "GSEA_results.csv")), row.names = FALSE)

## Visualization------------------------

library(enrichplot)

# Dot plot
dotplot(gsea_res, showCategory = 10, split = ".sign") + facet_grid(~.sign)

# Plot a single pathway
p0 <- gseaplot2(gsea_res, "HALLMARK_EPITHELIAL_MESENCHYMAL_TRANSITION", color = "red", pvalue_table = F)
p0
#ggsave(paste0(proj, "GSEA_plot0.png"), p0, width = 10, height = 8, dpi = 600)

# Plot three pathways in one figure
p1 <- gseaplot2(gsea_res, geneSetID = 1:3, 
                base_size = 18, # Base font size
                rel_heights = c(1.5, 0.3, 0.5), # Relative heights of subplots
                )
p1[[1]] <- p1[[1]] + theme(legend.position = c(0.7, 0.9),
                           panel.grid.major = element_blank(),
                           panel.grid.minor = element_blank())
p1[[3]] <- p1[[3]] + theme(panel.grid.major = element_blank(),
                           panel.grid.minor = element_blank())
p1
#ggsave(paste0(proj, "GSEA_plot3.pdf"), p1, width = 10, height = 9, dpi = 1000)

# Ridge plot for enrichment results
ridgeplot(gsea_res, showCategory = 20, fill = "pvalue")

# Dot plot
dotplot(gsea_res, showCategory = 20)



# Up/down-regulated enrichment lollipop plot----------------------------
library(cols4all)
library(ggrepel)
library(stringr)

# Process description text
yd$Description <- str_replace_all(yd$Description, "_", " ")
yd$Description <- str_wrap(yd$Description, width = 27)  # Width controls characters per line

# Define custom theme
mytheme3 <- theme(legend.position = 'right',
                  axis.text.y = element_blank(),
                  axis.ticks.y = element_blank(),
                  axis.title = element_text(size = 18),  # Axis title font size
                  legend.title = element_text(size = 18),  # Legend title font size
                  panel.grid.major = element_blank(),
                  panel.grid.minor = element_blank(),
                  panel.border = element_blank(),
                  axis.line.x = element_line(color = 'black', size = 1.1),
                  axis.text = element_text(size = 17),
                  plot.margin = margin(t = 5.5, r = 10, l = 5.5, b = 5.5),
                  legend.text = element_text(size = 15)) 

# Prepare plotting data:
yd$`-log10(adjusted-pvalue)` <- ifelse(yd$NES > 0, -log10(yd$p.adjust), -(-log10(yd$p.adjust)))
# Ensure "-log10(adjusted-pvalue)" is numeric
yd$`-log10(adjusted-pvalue)` <- as.numeric(as.character(yd$`-log10(adjusted-pvalue)`))
head(yd) # Downregulated pathways are assigned negative values for visualization distinction

# Set factor levels for plotting order (upregulated first, then downregulated):
level <- c(yd$Description[yd$`NES` > 0],
           yd$Description[yd$`NES` < 0])
yd$Description <- factor(yd$Description, levels = rev(level))

# Split data by up/down regulation:
up <- yd[which(yd$`NES` > 0),]
down <- yd[which(yd$`NES` < 0),]

# Create plot
p3 <- ggplot(yd, aes(x = `-log10(adjusted-pvalue)`, y = Description)) +
  geom_col(aes(fill = `NES`), width = 0.08) + # Add bar plot, narrow bars to lines
  geom_point(aes(size = setSize, color = `NES`)) + # Add scatter/bubble plot
  scale_size_continuous(range = c(3, 7)) +
  scale_color_continuous_c4a_div('div_gn_wh_rd', mid = 0, reverse = F) +
  scale_fill_continuous_c4a_div('div_gn_wh_rd', mid = 0, reverse = F) +
  scale_x_continuous(breaks = seq(-3, 3, by = 1),
                     labels = abs(seq(-3, 3, by = 1))) + 
  geom_text(data = up, aes(x = -0.1, y = Description, label = Description),
            size = 5.8, hjust = 1, vjust = 0.5) +  # Right-aligned labels
  geom_text(data = down, aes(x = 0.1, y = Description, label = Description),
            size = 5.8, hjust = 0, vjust = 0.5) +  # Left-aligned labels
  ylab('') +
  theme_bw() + mytheme3 

p3
ggsave(paste0(proj, "GSEA_bar.pdf"), p3, width = 10.5, height = 9, dpi = 1000)



